#include <kerneldec/ptx/module.hh>

#include "decode.hh"
#include "header_parser.hh"
#include "lexer.hh"

#include <algorithm>
#include <bit>
#include <charconv>
#include <cmath>
#include <compare>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

namespace kerneldec::ptx
{
	namespace
	{
		struct transparent_string_hash
		{
			using is_transparent = void;

			std::size_t operator()( std::string_view value ) const noexcept
			{
				return std::hash<std::string_view>{}( value );
			}
		};

		class module_parser final : private decode::context
		{
		public:
			explicit module_parser( lexer& input )
			    : input_( input )
			{
			}

			bool parse( module& result )
			{
				module_ = &result;
				if ( !advance() )
				{
					return false;
				}
				while ( current_.kind != token_kind::end )
				{
					if ( !parse_module_item() )
					{
						return false;
					}
				}
				// Unlike .sourceFileName, .loc_intermediate may precede its .file.
				std::optional<source_span> unresolved;
				for ( const auto& [ index, reference ] : debug_files_ )
				{
					if ( reference
					    && ( !unresolved
					        || reference->offset < unresolved->offset ) )
					{
						unresolved = reference;
					}
				}
				if ( unresolved )
				{
					return fail(
					    *unresolved, "undefined .loc_intermediate file index" );
				}
				if ( has_variadic_ )
				{
					resolve_variadic_extents();
				}
				return std::ranges::any_of( result.entries,
				           []( const entry& value )
				           {
					           return value.kind == entry_kind::kernel
					               || ( value.defined
					                   && value.linkage == linkage::visible );
				           } )
				    || fail( current_.span,
				        "expected at least one entry or .visible .func "
				        "definition" );
			}

			diagnostic take_error()
			{
				return std::move( *failure_ );
			}

		private:
			enum class symbol_kind
			{
				parameter,
				reg,
				// A `.reg .v2`/`.v4` vector: `lanes` element registers from `index`.
				vector_register,
				label,
				variable,
				prototype,
				call_targets,
				branch_targets,
			};
			struct symbol
			{
				symbol_kind kind;
				std::uint32_t index;
				std::uint32_t depth;
				std::uint8_t lanes{};
				std::uint8_t element_bytes{};
			};
			enum class element_use : std::uint8_t
			{
				none,
				addresses,
				values,
			};

			// ptxas accepts var[index] only for ld/ldu/st addresses and mov/cvta
			// values (not cvta.to). .shared::cluster still requires brackets.
			static element_use element_operands( std::string_view opcode )
			{
				if ( opcode.find( "::cluster" ) != std::string_view::npos )
				{
					return element_use::none;
				}
				const auto base = opcode.substr( 0, opcode.find( '.' ) );
				if ( base == "ld" || base == "ldu"
				    || ( base == "st" && !opcode.starts_with( "st.async" )
				        && !opcode.starts_with( "st.bulk" ) ) )
				{
					return element_use::addresses;
				}
				if ( base == "mov"
				    || ( base == "cvta" && !opcode.starts_with( "cvta.to" ) ) )
				{
					return element_use::values;
				}
				return element_use::none;
			}
			struct shadowed_symbol
			{
				std::string name;
				std::optional<symbol> previous;
			};
			enum class module_symbol_kind
			{
				variable,
				legacy_local,
				legacy_register,
				kernel,
				function,
			};
			struct module_symbol
			{
				module_symbol_kind kind;
				std::uint32_t index;
				std::uint8_t lanes{};
			};
			using linkage = linkage_kind;
			struct pending_label
			{
				std::size_t instruction_index;
				token target;
				decode::label_locator locate;
			};
			// Directive labels may be forward references. A call table, however, must
			// be visible at the call, before nested scopes close or names are shadowed.
			struct pending_directive
			{
				std::size_t instruction_index;
				token target;
				std::optional<symbol> visible;
			};
			struct pending_branch_target
			{
				std::size_t list;
				std::size_t element;
				token target;
			};

			bool fail( source_span span, std::string message ) override
			{
				if ( !failure_ )
				{
					failure_ = diagnostic{ span, std::move( message ) };
				}
				return false;
			}

			const token& current() const override
			{
				return current_;
			}

			std::expected<token, diagnostic> peek() override
			{
				return input_.peek();
			}

			bool advance() override
			{
				auto next = input_.next();
				if ( !next )
				{
					failure_ = std::move( next.error() );
					return false;
				}
				previous_end_ = current_.span.offset + current_.span.length;
				current_ = *next;
				return true;
			}

			bool expect( token_kind kind, std::string_view description )
			{
				if ( current_.kind != kind )
				{
					return fail( current_.span,
					    "expected " + std::string( description ) );
				}
				return advance();
			}

			bool expect( std::string_view text )
			{
				if ( current_.kind != token_kind::identifier
				    || current_.text != text )
				{
					return fail(
					    current_.span, "expected " + std::string( text ) );
				}
				return advance();
			}

			bool name( token& value )
			{
				if ( current_.kind != token_kind::identifier
				    || current_.text.find( '.' ) != std::string_view::npos
				    || current_.text == "WARP_SZ" )
				{
					return fail( current_.span, "expected a symbol name" );
				}
				value = current_;
				return advance();
			}

			bool declare( std::string_view value, source_span span, symbol_kind kind,
			    std::size_t index, std::uint8_t lanes = 0,
			    std::uint8_t element_bytes = 0 )
			{
				if ( index > std::numeric_limits<std::uint32_t>::max() )
				{
					return fail( span, "too many symbols" );
				}
				const symbol declared{ kind, static_cast<std::uint32_t>( index ),
				    depth_, lanes, element_bytes };
				const auto found = symbols_.find( value );
				if ( found != symbols_.end() && found->second.depth == depth_ )
				{
					return fail( span,
					    "duplicate symbol '" + std::string( value ) + "'" );
				}
				if ( depth_ > 1 )
				{
					shadowed_.push_back( { std::string( value ),
					    found == symbols_.end()
					        ? std::nullopt
					        : std::optional<symbol>( found->second ) } );
				}
				if ( found == symbols_.end() )
				{
					symbols_.emplace( value, declared );
				}
				else
				{
					found->second = declared;
				}
				return true;
			}

			const symbol* find_symbol( const token& value )
			{
				const auto found = symbols_.find( value.text );
				if ( found == symbols_.end() )
				{
					fail( value.span,
					    "undefined symbol '" + std::string( value.text )
					        + "'" );
					return nullptr;
				}
				return &found->second;
			}

			bool lookup( const token& value, symbol_kind kind, std::uint32_t& index )
			{
				const auto* found = find_symbol( value );
				if ( !found )
				{
					return false;
				}
				if ( found->kind != kind )
				{
					return fail( value.span,
					    found->kind == symbol_kind::vector_register
					            && kind == symbol_kind::reg
					        ? "vector registers are only vector operands; name "
					          "an "
					          "element with .x, .y, .z, or .w"
					        : "symbol has the wrong operand kind" );
				}
				index = found->index;
				return true;
			}

			void open_scope()
			{
				scopes_.push_back( shadowed_.size() );
				++depth_;
			}

			void close_scope()
			{
				for ( ; shadowed_.size() > scopes_.back(); shadowed_.pop_back() )
				{
					auto& restored = shadowed_.back();
					if ( restored.previous )
					{
						symbols_.find( restored.name )->second
						    = *restored.previous;
					}
					else
					{
						symbols_.erase( symbols_.find( restored.name ) );
					}
				}
				scopes_.pop_back();
				--depth_;
			}

			// Declaration bounds allow a literal or WARP_SZ, not expressions (ptxas 13.5).
			bool unsigned_literal( std::uint64_t& value )
			{
				if ( current_.text == "WARP_SZ" )
				{
					value = 32;
					return advance();
				}
				if ( current_.kind != token_kind::integer )
				{
					return fail( current_.span, "expected an integer literal" );
				}
				auto text = current_.text;
				if ( text.ends_with( 'U' ) )
				{
					text.remove_suffix( 1 );
				}
				int base = 10;
				if ( text.starts_with( "0x" ) || text.starts_with( "0X" ) )
				{
					base = 16;
					text.remove_prefix( 2 );
				}
				else if ( text.starts_with( "0b" ) || text.starts_with( "0B" ) )
				{
					base = 2;
					text.remove_prefix( 2 );
				}
				else if ( text.size() > 1 && text.front() == '0' )
				{
					base = 8;
				}
				const auto converted = std::from_chars(
				    text.data(), text.data() + text.size(), value, base );
				if ( converted.ec != std::errc{}
				    || converted.ptr != text.data() + text.size() )
				{
					return fail(
					    current_.span, "integer literal exceeds 64 bits" );
				}
				return advance();
			}

			// ISA 4.5.4-6: keep the type until the entire expression has folded.
			// Arithmetic on the bit pattern wraps even when the PTX type is signed.
			enum class constant_type
			{
				s64,
				u64,
				f64
			};

			struct constant
			{
				std::uint64_t bits{};
				constant_type type = constant_type::s64;

				bool floating() const
				{
					return type == constant_type::f64;
				}
			};

			static constexpr unsigned equality_precedence = 7;
			static constexpr unsigned relational_precedence = 8;
			static constexpr unsigned unary_precedence = 12;

			static unsigned precedence( token_kind kind )
			{
				switch ( kind )
				{
				case token_kind::question:
					return 1;
				case token_kind::logical_or:
					return 2;
				case token_kind::logical_and:
					return 3;
				case token_kind::pipe:
					return 4;
				case token_kind::caret:
					return 5;
				case token_kind::ampersand:
					return 6;
				case token_kind::equal_equal:
				case token_kind::not_equal:
					return equality_precedence;
				case token_kind::less:
				case token_kind::less_equal:
				case token_kind::greater:
				case token_kind::greater_equal:
					return relational_precedence;
				case token_kind::shift_left:
				case token_kind::shift_right:
					return 9;
				case token_kind::plus:
				case token_kind::minus:
					return 10;
				case token_kind::star:
				case token_kind::slash:
				case token_kind::percent:
					return 11;
				default:
					return 0;
				}
			}

			static bool compare_constants(
			    token_kind kind, std::partial_ordering order )
			{
				switch ( kind )
				{
				case token_kind::equal_equal:
					return order == 0;
				case token_kind::not_equal:
					return order != 0;
				case token_kind::less:
					return order < 0;
				case token_kind::greater:
					return order > 0;
				case token_kind::less_equal:
					return order <= 0;
				case token_kind::greater_equal:
					return order >= 0;
				default:
					std::unreachable();
				}
			}

			bool apply_floating( const token& op, constant& left, constant right )
			{
				static_assert( std::numeric_limits<double>::is_iec559 );
				const auto a = std::bit_cast<double>( left.bits );
				const auto b = std::bit_cast<double>( right.bits );
				double result;
				switch ( op.kind )
				{
				case token_kind::plus:
					result = a + b;
					break;
				case token_kind::minus:
					result = a - b;
					break;
				case token_kind::star:
					result = a * b;
					break;
				case token_kind::slash:
					if ( b == 0.0 )
					{
						return fail( op.span,
						    "division by zero in constant expression" );
					}
					result = a / b;
					break;
				default:
					return fail(
					    op.span, "operator requires integer operands" );
				}
				if ( std::isnan( result ) )
				{
					// ptxas 13.5 quiets an input NaN, preferring the right one
					// for + and *; invalid operations produce negative quiet NaN.
					const bool prefer_right = op.kind == token_kind::plus
					    || op.kind == token_kind::star;
					if ( std::isnan( b )
					    && ( prefer_right || !std::isnan( a ) ) )
					{
						left.bits = right.bits;
					}
					else if ( !std::isnan( a ) )
					{
						left.bits = 0xfff8000000000000ULL;
					}
					left.bits |= 0x0008000000000000ULL;
				}
				else
				{
					left.bits = std::bit_cast<std::uint64_t>( result );
				}
				return true;
			}

			bool apply_binary(
			    const token& op, unsigned level, constant& left, constant right )
			{
				if ( left.floating() != right.floating() )
				{
					return fail( op.span,
					    "cannot mix integer and floating-point "
					    "constant operands" );
				}
				const auto a = left.bits;
				const auto b = right.bits;
				const auto x = static_cast<std::int64_t>( a );
				const auto y = static_cast<std::int64_t>( b );
				const auto promoted = left.type == constant_type::u64
				        || right.type == constant_type::u64
				    ? constant_type::u64
				    : constant_type::s64;
				if ( level == equality_precedence
				    || level == relational_precedence )
				{
					const auto order = left.floating()
					    ? std::bit_cast<double>( a )
					        <=> std::bit_cast<double>( b )
					    : ( promoted == constant_type::u64 ? a <=> b
					                                       : x <=> y );
					left = { compare_constants( op.kind, order ) };
					return true;
				}
				if ( left.floating() )
				{
					return apply_floating( op, left, right );
				}
				switch ( op.kind )
				{
				case token_kind::plus:
					left = { a + b, promoted };
					break;
				case token_kind::minus:
					left = { a - b, promoted };
					break;
				case token_kind::star:
					left = { a * b, promoted };
					break;
				case token_kind::slash:
				case token_kind::percent:
					if ( b == 0 )
					{
						return fail( op.span,
						    "division by zero in constant expression" );
					}
					if ( op.kind == token_kind::percent )
					{
						// ptxas 13.5: (-2 % -1) >> 63 is 1, not -1 as in Table 5.
						left = { a % b, constant_type::u64 };
					}
					else if ( promoted == constant_type::u64 )
					{
						left = { a / b, promoted };
					}
					else
					{
						if ( x == std::numeric_limits<std::int64_t>::min()
						    && y == -1 )
						{
							return fail( op.span,
							    "signed division overflow in constant "
							    "expression" );
						}
						left = { static_cast<std::uint64_t>( x / y ) };
					}
					break;
				// ptxas 13.5 masks constant shift counts, unlike shl/shr.
				case token_kind::shift_left:
					left.bits = a << ( b & 63 );
					break;
				case token_kind::shift_right:
					left.bits = left.type == constant_type::u64
					    ? a >> ( b & 63 )
					    : static_cast<std::uint64_t>( x >> ( b & 63 ) );
					break;
				case token_kind::ampersand:
					left = { a & b, promoted };
					break;
				case token_kind::pipe:
					left = { a | b, promoted };
					break;
				case token_kind::caret:
					left = { a ^ b, promoted };
					break;
				case token_kind::logical_and:
					left = { a != 0 && b != 0 };
					break;
				case token_kind::logical_or:
					left = { a != 0 || b != 0 };
					break;
				default:
					std::unreachable();
				}
				return true;
			}

			bool constant_primary( constant& value, unsigned depth )
			{
				const auto kind = current_.kind;
				const auto span = current_.span;
				if ( kind == token_kind::left_paren )
				{
					if ( !advance() )
					{
						return false;
					}
					if ( current_.text.starts_with( '.' )
					    && current_.kind == token_kind::identifier )
					{
						const auto cast_span = current_.span;
						const bool to_unsigned = current_.text == ".u64";
						if ( !to_unsigned && current_.text != ".s64" )
						{
							return fail( current_.span,
							    "expected .s64 or .u64 cast" );
						}
						if ( !advance()
						    || !expect( token_kind::right_paren, "')'" )
						    || !parse_constant(
						        value, unary_precedence, depth + 1 ) )
						{
							return false;
						}
						if ( value.floating() )
						{
							return fail( cast_span,
							    "cannot cast a floating-point constant "
							    "to an integer" );
						}
						value.type = to_unsigned ? constant_type::u64
						                         : constant_type::s64;
						return true;
					}
					return parse_constant( value, 1, depth + 1 )
					    && expect( token_kind::right_paren, "')'" );
				}
				if ( kind == token_kind::plus || kind == token_kind::minus
				    || kind == token_kind::tilde || kind == token_kind::bang )
				{
					if ( !advance()
					    || !parse_constant(
					        value, unary_precedence, depth + 1 ) )
					{
						return false;
					}
					if ( kind == token_kind::minus )
					{
						value.bits = value.floating()
						    ? value.bits ^ ( std::uint64_t{ 1 } << 63 )
						    : 0 - value.bits;
					}
					else if ( value.floating() && kind != token_kind::plus )
					{
						return fail(
						    span, "operator requires an integer operand" );
					}
					else if ( kind == token_kind::tilde )
					{
						value = { ~value.bits, constant_type::u64 };
					}
					else if ( kind == token_kind::bang )
					{
						value = { value.bits == 0 };
					}
					return true;
				}
				if ( kind == token_kind::floating )
				{
					if ( single_literal() )
					{
						return fail( span, single_expression_error );
					}
					value.type = constant_type::f64;
					return floating_literal( value.bits );
				}
				const bool suffix = current_.text.ends_with( 'U' );
				if ( !unsigned_literal( value.bits ) )
				{
					return false;
				}
				if ( suffix
				    || value.bits > std::numeric_limits<std::int64_t>::max() )
				{
					value.type = constant_type::u64;
				}
				return true;
			}

			bool parse_constant( constant& value, unsigned minimum, unsigned depth )
			{
				if ( depth >= 128 )
				{
					return fail( current_.span,
					    "constant expression nested too deeply" );
				}
				if ( !constant_primary( value, depth ) )
				{
					return false;
				}
				for ( ;; )
				{
					const auto level = precedence( current_.kind );
					if ( level < minimum )
					{
						return true;
					}
					const auto op = current_;
					if ( !advance() )
					{
						return false;
					}
					constant right;
					if ( op.kind == token_kind::question )
					{
						if ( value.floating() )
						{
							return fail( op.span,
							    "conditional requires an integer "
							    "predicate" );
						}
						// ptxas evaluates both arms (including errors), but keeps
						// the selected arm's type rather than normalizing the pair.
						constant other;
						if ( !parse_constant( right, 1, depth + 1 )
						    || !expect( token_kind::colon, "':'" )
						    || !parse_constant( other, 1, depth + 1 ) )
						{
							return false;
						}
						// Table 5 allows two .f64 arms, though ptxas 13.5
						// currently insists on integers for both.
						if ( right.floating() != other.floating() )
						{
							return fail( op.span,
							    "conditional arms must both be "
							    "integers "
							    "or both floating-point" );
						}
						value = value.bits != 0 ? right : other;
					}
					else if ( !parse_constant( right, level + 1, depth + 1 )
					    || !apply_binary( op, level, value, right ) )
					{
						return false;
					}
				}
			}

			bool integer_expression( std::uint64_t& bits )
			{
				const auto start = current_.span.offset;
				constant value;
				if ( !parse_constant( value, 1, 0 ) )
				{
					return false;
				}
				if ( value.floating() )
				{
					return fail( { start, previous_end_ - start },
					    "expected an integer constant expression" );
				}
				bits = value.bits;
				return true;
			}

			static constexpr auto single_expression_error
			    = "single-precision hexadecimal literals cannot be used in constant "
			      "expressions";

			bool single_literal() const
			{
				return current_.kind == token_kind::floating
				    && ( current_.text.starts_with( "0f" )
				        || current_.text.starts_with( "0F" ) );
			}

			bool floating_literal( std::uint64_t& bits )
			{
				const auto text = current_.text;
				if ( text.size() > 1
				    && std::string_view( "fFdD" ).contains( text[ 1 ] ) )
				{
					static_cast<void>( std::from_chars( text.data() + 2,
					    text.data() + text.size(), bits, 16 ) );
					return advance();
				}
				double value{};
				const auto converted = std::from_chars(
				    text.data(), text.data() + text.size(), value );
				if ( converted.ec != std::errc{}
				    || converted.ptr != text.data() + text.size() )
				{
					return fail( current_.span,
					    "floating-point literal is out of range" );
				}
				bits = std::bit_cast<std::uint64_t>( value );
				return advance();
			}

			bool literal( operand& result ) override
			{
				const auto start = current_.span.offset;
				immediate value{};
				if ( single_literal() )
				{
					const auto span = current_.span;
					value.kind = literal_kind::single_precision_bits;
					if ( !floating_literal( value.value ) )
					{
						return false;
					}
					if ( precedence( current_.kind ) != 0 )
					{
						return fail( span, single_expression_error );
					}
				}
				else
				{
					constant folded;
					if ( !parse_constant( folded, 1, 0 ) )
					{
						return false;
					}
					value = { folded.bits,
					    folded.floating() ? literal_kind::double_precision
					                      : literal_kind::integer };
				}
				result = { value, { start, previous_end_ - start } };
				return true;
			}

			const symbol* vector_register_ahead() const
			{
				if ( current_.kind != token_kind::identifier )
				{
					return nullptr;
				}
				const auto found = symbols_.find( current_.text );
				return found != symbols_.end()
				        && found->second.kind == symbol_kind::vector_register
				    ? &found->second
				    : nullptr;
			}

			bool vector_element_ahead() const
			{
				if ( current_.kind != token_kind::identifier )
				{
					return false;
				}
				const auto dot = current_.text.rfind( '.' );
				if ( dot == std::string_view::npos || dot == 0 )
				{
					return false;
				}
				const auto found = symbols_.find( current_.text.substr( 0, dot ) );
				return found != symbols_.end()
				    && found->second.kind == symbol_kind::vector_register;
			}

			// ISA 6.4.3: xyzw and rgba name the same scalar registers.
			bool vector_element( register_operand& result )
			{
				const auto text = current_.text;
				const auto dot = text.rfind( '.' );
				const auto& vector = symbols_.find( text.substr( 0, dot ) )->second;
				const auto selector = text.substr( dot + 1 );
				constexpr std::string_view positions = "xyzw";
				constexpr std::string_view colors = "rgba";
				auto lane = selector.size() == 1
				    ? positions.find( selector.front() )
				    : std::string_view::npos;
				if ( lane == std::string_view::npos && selector.size() == 1 )
				{
					lane = colors.find( selector.front() );
				}
				if ( lane == std::string_view::npos || lane >= vector.lanes )
				{
					return fail( current_.span,
					    "'." + std::string( selector )
					        + "' is not an element of a "
					        + std::to_string( vector.lanes )
					        + "-element vector register" );
				}
				result = { { vector.index + static_cast<std::uint32_t>( lane ) },
				    current_.span };
				return advance();
			}

			bool reg( register_operand& result ) override
			{
				if ( vector_element_ahead() )
				{
					return vector_element( result );
				}
				token value;
				if ( !name( value )
				    || !lookup( value, symbol_kind::reg, result.id.index ) )
				{
					return false;
				}
				result.span = value.span;
				return true;
			}

			bool vector_ahead() const override
			{
				return current_.kind == token_kind::left_brace
				    || vector_register_ahead();
			}

			bool vector_register( vector_operand& result ) override
			{
				const auto* vector = vector_register_ahead();
				if ( !vector )
				{
					return fail( current_.span, "expected '{'" );
				}
				result.count = vector->lanes;
				for ( std::uint8_t lane = 0; lane < vector->lanes; ++lane )
				{
					result.elements[ lane ] = {
					    register_id{ vector->index + lane }, current_.span };
				}
				result.span = current_.span;
				return advance();
			}

			bool selected_register( register_operand& result, token& selector ) override
			{
				if ( current_.kind != token_kind::identifier )
				{
					return fail( current_.span, "expected a symbol name" );
				}
				const auto dot
				    = std::min( current_.text.find( '.' ), current_.text.size() );
				const token value{ token_kind::identifier,
				    current_.text.substr( 0, dot ), { current_.span.offset, dot } };
				selector = { token_kind::identifier,
				    current_.text.substr(
				        std::min( dot + 1, current_.text.size() ) ),
				    { current_.span.offset + dot, current_.span.length - dot } };
				if ( !lookup( value, symbol_kind::reg, result.id.index ) )
				{
					return false;
				}
				result.span = value.span;
				return advance();
			}

			bool destination( register_or_sink& result, bool allow_sink ) override
			{
				if ( current_.kind == token_kind::sink )
				{
					if ( !allow_sink )
					{
						return fail( current_.span,
						    "sink symbol '_' is not allowed here" );
					}
					result = { std::nullopt, current_.span };
					return advance();
				}
				register_operand value;
				if ( !reg( value ) )
				{
					return false;
				}
				result = { value.id, value.span };
				return true;
			}

			bool second_destination(
			    std::optional<register_or_sink>& result, bool allow_sink ) override
			{
				result.reset();
				if ( current_.kind != token_kind::pipe )
				{
					return true;
				}
				return advance() && destination( result.emplace(), allow_sink );
			}

			bool vector(
			    vector_operand& result, std::size_t count, bool allow_sink ) override
			{
				if ( const auto* vector = vector_register_ahead() )
				{
					return vector->lanes == count
					    ? vector_register( result )
					    : fail( current_.span,
					          "expected " + std::to_string( count )
					              + " vector elements" );
				}
				const auto start = current_.span.offset;
				if ( !expect( token_kind::left_brace, "'{'" ) )
				{
					return false;
				}
				result.count = 0;
				for ( ;; )
				{
					if ( result.count == count )
					{
						return fail(
						    { start,
						        current_.span.offset + current_.span.length
						            - start },
						    "expected " + std::to_string( count )
						        + " vector elements" );
					}
					if ( !destination(
					         result.elements[ result.count ], allow_sink ) )
					{
						return false;
					}
					++result.count;
					if ( current_.kind != token_kind::comma )
					{
						break;
					}
					if ( !advance() )
					{
						return false;
					}
				}
				result.span = {
				    start, current_.span.offset + current_.span.length - start };
				if ( current_.kind == token_kind::right_brace
				    && result.count != count )
				{
					return fail( result.span,
					    "expected " + std::to_string( count )
					        + " vector elements" );
				}
				return expect( token_kind::right_brace, "'}'" );
			}

			bool source_vector( ptx::source_vector& result, std::size_t count ) override
			{
				if ( const auto* vector = vector_register_ahead() )
				{
					if ( vector->lanes != count )
					{
						return fail( current_.span,
						    "expected " + std::to_string( count )
						        + " vector elements" );
					}
					result.elements.reserve( count );
					for ( std::uint8_t lane = 0; lane < vector->lanes; ++lane )
					{
						result.elements.push_back(
						    { register_id{ vector->index + lane },
						        current_.span } );
					}
					result.span = current_.span;
					return advance();
				}
				const auto start = current_.span.offset;
				if ( !expect( token_kind::left_brace, "'{'" ) )
				{
					return false;
				}
				result.elements.reserve( count );
				for ( ;; )
				{
					if ( result.elements.size() == count )
					{
						return fail(
						    { start,
						        current_.span.offset + current_.span.length
						            - start },
						    "expected " + std::to_string( count )
						        + " vector elements" );
					}
					auto& element = result.elements.emplace_back();
					if ( current_.kind == token_kind::identifier
					    && current_.text != "WARP_SZ" )
					{
						register_operand value;
						if ( !reg( value ) )
						{
							return false;
						}
						element = { value.id, value.span };
					}
					else if ( !literal( element ) )
					{
						return false;
					}
					if ( current_.kind != token_kind::comma )
					{
						break;
					}
					if ( !advance() )
					{
						return false;
					}
				}
				result.span = {
				    start, current_.span.offset + current_.span.length - start };
				if ( current_.kind == token_kind::right_brace
				    && result.elements.size() != count )
				{
					return fail( result.span,
					    "expected " + std::to_string( count )
					        + " vector elements" );
				}
				return expect( token_kind::right_brace, "'}'" );
			}

			bool source( operand& result ) override
			{
				if ( current_.kind != token_kind::identifier
				    || current_.text == "WARP_SZ" )
				{
					return literal( result );
				}
				if ( vector_element_ahead() )
				{
					register_operand element;
					if ( !vector_element( element ) )
					{
						return false;
					}
					result = { element.id, element.span };
					return true;
				}
				if ( element_operands_ == element_use::values )
				{
					auto next = input_.peek();
					if ( !next )
					{
						failure_ = std::move( next.error() );
						return false;
					}
					if ( next->kind == token_kind::left_bracket )
					{
						address_operand element;
						if ( !element_address( element, false ) )
						{
							return false;
						}
						result = { element, element.span };
						return true;
					}
				}
				token value;
				if ( !name( value ) )
				{
					return false;
				}
				const auto local = symbols_.find( value.text );
				if ( local == symbols_.end() )
				{
					const auto global = globals_.find( value.text );
					if ( global == globals_.end() )
					{
						return fail( value.span,
						    "undefined symbol '" + std::string( value.text )
						        + "'" );
					}
					if ( global->second.kind != module_symbol_kind::function
					    && !( global->second.kind == module_symbol_kind::kernel
					        && element_operands_ == element_use::values ) )
					{
						return fail( value.span,
						    "symbol has the wrong operand kind" );
					}
					result
					    = { function_id{ global->second.index }, value.span };
					return true;
				}
				const auto& found = local->second;
				if ( found.kind == symbol_kind::reg )
				{
					result = { register_id{ found.index }, value.span };
				}
				else if ( found.kind == symbol_kind::variable )
				{
					result = { symbol_id{ found.index }, value.span };
				}
				else if ( found.kind == symbol_kind::parameter )
				{
					result = { parameter_id{ found.index }, value.span };
				}
				else
				{
					return fail(
					    value.span, "symbol has the wrong operand kind" );
				}
				return true;
			}

			bool comma() override
			{
				return expect( token_kind::comma, "','" );
			}

			// In var[index], a constant index scales by element size modulo 2^32 (sm_120).
			bool element_address( address_operand& result, bool parameter_space )
			{
				const auto start = current_.span.offset;
				token base;
				if ( !name( base ) )
				{
					return false;
				}
				const auto* found = find_symbol( base );
				if ( !found )
				{
					return false;
				}
				bool array{};
				std::uint32_t scale{};
				if ( found->kind == symbol_kind::variable )
				{
					const auto modules = entry_->module_variables;
					const auto& declared = found->index < modules
					    ? module_->variables[ found->index ]
					    : entry_->variables[ found->index - modules ];
					array = declared.array;
					scale = declared.type.bits / 8u;
					result.base = symbol_id{ found->index };
				}
				else if ( found->kind == symbol_kind::parameter && parameter_space )
				{
					array = found->element_bytes != 0;
					scale = found->element_bytes;
					result.base = parameter_id{ found->index };
				}
				else
				{
					return fail( base.span,
					    found->kind == symbol_kind::parameter
					        ? "parameter array elements require ld.param"
					        : "symbol has the wrong operand kind" );
				}
				result.base_span = base.span;
				if ( current_.kind != token_kind::left_bracket )
				{
					return fail( current_.span, "expected '['" );
				}
				if ( !array )
				{
					return fail(
					    base.span, "array indexing on a non-array symbol" );
				}
				if ( !advance() )
				{
					return false;
				}
				if ( current_.kind == token_kind::identifier
				    && current_.text != "WARP_SZ" )
				{
					register_operand index;
					if ( !reg( index ) )
					{
						return false;
					}
					if ( parameter_space
					    && found->kind != symbol_kind::parameter )
					{
						return fail( index.span,
						    "register indexes into call parameters are "
						    "unsupported" );
					}
					std::uint64_t addend{};
					if ( current_.kind == token_kind::plus
					    && ( !advance() || !integer_expression( addend ) ) )
					{
						return false;
					}
					result.element = array_index{
					    index, static_cast<std::uint32_t>( addend ), scale };
				}
				else
				{
					std::uint64_t index{};
					if ( !integer_expression( index ) )
					{
						return false;
					}
					result.offset = static_cast<std::uint32_t>( index * scale );
				}
				result.span = {
				    start, current_.span.offset + current_.span.length - start };
				return expect( token_kind::right_bracket, "']'" );
			}

			bool address( address_operand& result, memory_space space ) override
			{
				if ( element_operands_ == element_use::addresses
				    && current_.kind == token_kind::identifier )
				{
					auto next = input_.peek();
					if ( !next )
					{
						failure_ = std::move( next.error() );
						return false;
					}
					if ( next->kind == token_kind::left_bracket )
					{
						return element_address(
						    result, space == memory_space::param );
					}
				}
				const auto start = current_.span.offset;
				if ( !expect( token_kind::left_bracket, "'['" ) )
				{
					return false;
				}
				if ( current_.kind == token_kind::integer
				    || current_.text == "WARP_SZ"
				    || current_.kind == token_kind::left_paren
				    || current_.kind == token_kind::tilde
				    || current_.kind == token_kind::bang
				    || current_.kind == token_kind::plus
				    || current_.kind == token_kind::minus )
				{
					operand absolute;
					if ( !literal( absolute ) )
					{
						return false;
					}
					const auto end
					    = current_.span.offset + current_.span.length;
					if ( !expect( token_kind::right_bracket, "']'" ) )
					{
						return false;
					}
					return fail( { start, end - start },
					    "absolute addresses are unsupported: ptxas accepts "
					    "them only in .local, "
					    "whose layout it owns" );
				}
				if ( vector_element_ahead() )
				{
					register_operand element;
					if ( !vector_element( element ) )
					{
						return false;
					}
					result.base = element.id;
					result.base_span = element.span;
				}
				else
				{
					token base;
					if ( !name( base ) )
					{
						return false;
					}
					const auto* found = find_symbol( base );
					if ( !found )
					{
						return false;
					}
					if ( space == memory_space::param
					    && found->kind == symbol_kind::parameter )
					{
						result.base = parameter_id{ found->index };
					}
					else if ( found->kind == symbol_kind::reg )
					{
						result.base = register_id{ found->index };
					}
					else if ( found->kind == symbol_kind::variable )
					{
						result.base = symbol_id{ found->index };
					}
					else
					{
						return fail( base.span,
						    "symbol has the wrong operand kind" );
					}
					result.base_span = base.span;
				}
				if ( current_.kind == token_kind::plus
				    || current_.kind == token_kind::minus )
				{
					const auto offset_start = current_.span.offset;
					// PTX permits +expr (including +-n); [base-n] takes a single magnitude.
					const bool subtract = current_.kind == token_kind::minus;
					std::uint64_t bits{};
					if ( !advance()
					    || !( subtract ? unsigned_literal( bits )
					                   : integer_expression( bits ) ) )
					{
						return false;
					}
					const auto offset = static_cast<std::int64_t>( bits );
					if ( subtract ? bits > 0x80000000u
					              : !std::in_range<std::int32_t>( offset ) )
					{
						return fail(
						    { offset_start, previous_end_ - offset_start },
						    "address offset exceeds 32 bits" );
					}
					result.offset = subtract ? -offset : offset;
				}
				result.span = {
				    start, current_.span.offset + current_.span.length - start };
				return expect( token_kind::right_bracket, "']'" );
			}

			bool declaration_type( scalar_type& result, bool register_parameter )
			{
				// CUDA 12+ has no texture or surface references (nvcc cannot declare one).
				if ( current_.text == ".texref" || current_.text == ".samplerref"
				    || current_.text == ".surfref" )
				{
					return fail( current_.span,
					    "'" + std::string( current_.text )
					        + "' variables are unsupported: CUDA has no "
					          "texture, sampler "
					          "or surface references" );
				}
				const auto parsed = current_.text.starts_with( '.' )
				    ? parse_scalar_type( current_.text.substr( 1 ) )
				    : std::nullopt;
				// ptxas has no .bf16/.bf16x2 storage types; such values live in .b16/.b32.
				if ( !parsed || parsed->kind == type_class::brain_float
				    || parsed->kind == type_class::brain_float_pair )
				{
					return fail( current_.span,
					    "unknown type '" + std::string( current_.text ) + "'" );
				}
				if ( register_parameter && parsed->kind == type_class::predicate )
				{
					return fail(
					    current_.span, "predicate parameters are unsupported" );
				}
				if ( register_parameter && parsed->bits == 128 )
				{
					return fail( current_.span,
					    "'.b128' register parameters are unsupported" );
				}
				result = *parsed;
				return advance();
			}

			enum class parameter_role
			{
				input,
				result,
				prototype,
			};

			bool parse_parameters( bool function )
			{
				if ( !expect( token_kind::left_paren, "'('" ) )
				{
					return false;
				}
				if ( current_.kind == token_kind::right_paren )
				{
					return advance();
				}
				for ( ;; )
				{
					parameter_declaration value;
					std::uint8_t element_bytes{};
					if ( function )
					{
						variable_declaration declared;
						if ( !callable_parameter(
						         value, declared, parameter_role::input ) )
						{
							return false;
						}
						// Small device arrays have already been flattened to an ABI word.
						if ( declared.array )
						{
							element_bytes = declared.type.bits / 8u;
						}
					}
					else if ( !kernel_parameter( value ) )
					{
						return false;
					}
					else if ( value.count != 0 )
					{
						element_bytes = value.type.bits / 8u;
					}
					if ( value.reg ? !declare_register_parameter( value )
					               : !declare( value.name, value.span,
					                     symbol_kind::parameter,
					                     entry_->parameters.size(), 0,
					                     element_bytes ) )
					{
						return false;
					}
					entry_->parameters.push_back( std::move( value ) );
					if ( current_.kind == token_kind::right_paren )
					{
						return advance();
					}
					if ( !comma() )
					{
						return false;
					}
				}
			}

			// Kernel array counts and indexes use scalar elements, even for vectors.
			bool kernel_parameter( parameter_declaration& result )
			{
				variable_declaration declared;
				declared.space = memory_space::param;
				if ( !expect( ".param" ) || !variable_prefix( declared ) )
				{
					return false;
				}
				const bool pointer = current_.kind == token_kind::identifier
				    && ( current_.text == ".ptr"
				        || current_.text.starts_with( ".ptr." ) );
				if ( pointer )
				{
					const auto kind = declared.type.kind;
					if ( ( kind != type_class::bit
					         && kind != type_class::unsigned_integer
					         && kind != type_class::signed_integer )
					    || ( declared.type.bits != 32
					        && declared.type.bits != 64 ) )
					{
						return fail( current_.span,
						    "'.ptr' requires a 32- or 64-bit integer "
						    "parameter" );
					}
					if ( !pointer_attribute( result ) )
					{
						return false;
					}
				}
				bool unsized{};
				if ( !variable_name( declared, unsized ) )
				{
					return false;
				}
				if ( unsized )
				{
					return fail( declared.span,
					    "kernel parameter arrays must be sized" );
				}
				if ( !parameter_shape( declared, true ) )
				{
					return false;
				}
				if ( pointer && declared.count != 0 )
				{
					return fail(
					    declared.span, "'.ptr' parameters cannot be arrays" );
				}
				result.name = declared.name;
				result.span = declared.span;
				result.type = declared.type;
				result.count = declared.count;
				result.alignment = declared.alignment;
				return true;
			}

			// ISA 5.1.6.3: bare .ptr means generic memory; no .ptr means unknown.
			bool pointer_attribute( parameter_declaration& result )
			{
				enum class part
				{
					pointer,
					space,
					alignment,
					done,
				};
				std::optional<memory_space> space;
				std::uint32_t alignment{};
				auto next = part::pointer;
				while ( next != part::done
				    && current_.kind == token_kind::identifier
				    && current_.text.starts_with( '.' ) )
				{
					const auto span = current_.span;
					auto text = current_.text.substr( 1 );
					bool align = false;
					while ( !text.empty() )
					{
						const auto end = text.find( '.' );
						const auto word = text.substr( 0, end );
						text = end == std::string_view::npos
						    ? std::string_view{}
						    : text.substr( end + 1 );
						if ( next == part::pointer && word == "ptr" )
						{
							next = part::space;
						}
						else if ( next == part::space
						    && ( word == "const" || word == "global"
						        || word == "local" || word == "shared" ) )
						{
							space = word == "const"
							    ? memory_space::constant
							    : word == "global"
							    ? memory_space::global
							    : word == "local"
							    ? memory_space::local
							    : memory_space::shared;
							next = part::alignment;
						}
						else if ( ( next == part::space
						              || next == part::alignment )
						    && word == "align" && text.empty() )
						{
							align = true;
							next = part::done;
						}
						else
						{
							return fail( span,
							    "unsupported parameter attribute '."
							        + std::string( word ) + "'" );
						}
					}
					if ( !advance() )
					{
						return false;
					}
					if ( align )
					{
						const auto value_span = current_.span;
						std::uint64_t value{};
						if ( !unsigned_literal( value ) )
						{
							return false;
						}
						if ( !std::has_single_bit( value )
						    || value > 0x80000000u )
						{
							return fail( value_span,
							    "alignment must be a power of two" );
						}
						alignment = static_cast<std::uint32_t>( value );
					}
				}
				result.pointer_space = space.value_or( memory_space::generic );
				result.pointer_alignment = alignment;
				return true;
			}

			bool declare_register_parameter( parameter_declaration& value )
			{
				value.binding = register_id{
				    static_cast<std::uint32_t>( entry_->registers.size() ) };
				return declare_register(
				    value.name, value.span, value.type, value.lanes );
			}

			// The device ABI passes 1-, 2-, 4- and 8-byte .param byte arrays as
			// bit scalars of the same size. Other arrays retain their element type.
			bool callable_parameter( parameter_declaration& result,
			    variable_declaration& declared, parameter_role role )
			{
				const bool prototype = role == parameter_role::prototype;
				if ( current_.kind == token_kind::identifier
				    && current_.text == ".reg" )
				{
					result.reg = true;
					if ( !register_type( result.type, result.lanes, true ) )
					{
						return false;
					}
					if ( prototype )
					{
						if ( current_.kind != token_kind::sink )
						{
							return fail(
							    current_.span, "expected '_'" );
						}
						result.name = current_.text;
						result.span = current_.span;
						return advance();
					}
					token value;
					if ( !name( value ) )
					{
						return false;
					}
					result.name = value.text;
					result.span = value.span;
					return true;
				}
				if ( !expect( ".param" ) )
				{
					return false;
				}
				declared.space = memory_space::param;
				bool unsized{};
				if ( !variable_prefix( declared )
				    || !variable_name( declared, unsized, prototype ) )
				{
					return false;
				}
				if ( !parameter_shape( declared, false ) )
				{
					return false;
				}
				if ( unsized )
				{
					if ( role != parameter_role::input
					    || current_.kind != token_kind::right_paren
					    || declared.type.kind != type_class::bit
					    || declared.type.bits != 8 )
					{
						return fail( declared.span,
						    "only a final .func .param .b8 input may be "
						    "unsized" );
					}
					result.variadic = true;
					has_variadic_ = true;
				}
				const auto bytes = variable_bytes( declared );
				const bool scalar
				    = bytes == 1 || bytes == 2 || bytes == 4 || bytes == 8;
				result.name = declared.name;
				result.span = declared.span;
				result.type = declared.count == 0 || !scalar
				    ? declared.type
				    : scalar_type{
				          type_class::bit, static_cast<std::uint8_t>( bytes * 8 ) };
				result.count = scalar ? 0 : declared.count;
				result.alignment = declared.alignment;
				result.flattened = declared.array;
				return true;
			}

			bool parameter_shape( const variable_declaration& declared, bool kernel )
			{
				if ( declared.vector != 0 && ( !kernel || !declared.array ) )
				{
					return fail(
					    declared.span, "vector parameters are unsupported" );
				}
				if ( extents_.size() > 1 )
				{
					return fail( declared.span,
					    "multidimensional parameter arrays are unsupported" );
				}
				return true;
			}

			bool variable_prefix( variable_declaration& result )
			{
				std::uint64_t alignment = 0;
				source_span alignment_span{};
				if ( current_.kind == token_kind::identifier
				    && current_.text == ".align" )
				{
					if ( !advance() )
					{
						return false;
					}
					alignment_span = current_.span;
					if ( !unsigned_literal( alignment ) )
					{
						return false;
					}
					if ( !std::has_single_bit( alignment )
					    || alignment > 0x80000000u )
					{
						return fail( alignment_span,
						    "alignment must be a power of two" );
					}
				}
				result.vector = 0;
				const auto vector_span = current_.span;
				if ( current_.kind == token_kind::identifier
				    && ( current_.text == ".v2" || current_.text == ".v4" ) )
				{
					result.vector = current_.text == ".v2" ? 2 : 4;
					if ( !advance() )
					{
						return false;
					}
				}
				const auto type_span = current_.span;
				if ( !declaration_type( result.type, false ) )
				{
					return false;
				}
				if ( result.type.kind == type_class::predicate )
				{
					return fail( type_span,
					    "predicate variables must be declared in the register "
					    "state "
					    "space" );
				}
				// ISA 5.4.2: vectors hold at most 128 bits.
				if ( result.vector * result.type.bits > 128 )
				{
					return fail( { vector_span.offset,
					                 type_span.offset + type_span.length
					                     - vector_span.offset },
					    "vector variables cannot exceed 128 bits" );
				}
				const auto element = result.type.bits / 8u;
				// ISA 5.4.5: vectors default to the alignment of the whole vector.
				if ( alignment == 0 )
				{
					alignment
					    = element * std::max<unsigned>( result.vector, 1 );
				}
				else if ( alignment < element )
				{
					return fail( alignment_span,
					    "alignment is smaller than the element size" );
				}
				result.alignment = static_cast<std::uint32_t>( alignment );
				return true;
			}

			// Extents are outermost first, zero if unsized. The scalar element
			// count is zero for both unsized arrays and non-vector scalars.
			bool variable_name(
			    variable_declaration& result, bool& unsized, bool placeholder = false )
			{
				unsized = false;
				result.count = 0;
				extents_.clear();
				if ( placeholder )
				{
					if ( current_.kind != token_kind::sink )
					{
						return fail( current_.span, "expected '_'" );
					}
					result.name = current_.text;
					result.span = current_.span;
					if ( !advance() )
					{
						return false;
					}
				}
				else
				{
					token value;
					if ( !name( value ) )
					{
						return false;
					}
					result.name = value.text;
					result.span = value.span;
				}
				const std::uint64_t lanes
				    = std::max<std::uint8_t>( result.vector, 1 );
				const std::uint64_t limit
				    = std::numeric_limits<std::uint32_t>::max()
				    / ( result.type.bits / 8u );
				std::uint64_t elements = lanes;
				while ( current_.kind == token_kind::left_bracket )
				{
					if ( !advance() )
					{
						return false;
					}
					if ( current_.kind == token_kind::right_bracket
					    && extents_.empty() )
					{
						unsized = true;
						extents_.push_back( 0 );
					}
					else
					{
						const auto count_span = current_.span;
						std::uint64_t extent{};
						if ( !unsigned_literal( extent ) )
						{
							return false;
						}
						if ( extent == 0 || extent > limit / elements )
						{
							return fail( count_span,
							    "array size is out of range" );
						}
						elements *= extent;
						extents_.push_back( extent );
					}
					if ( !expect( token_kind::right_bracket, "']'" ) )
					{
						return false;
					}
				}
				result.count = unsized || ( extents_.empty() && result.vector == 0 )
				    ? 0
				    : elements;
				result.array = !extents_.empty();
				result.multidimensional = extents_.size() > 1;
				return true;
			}

			// Element size includes inner dimensions and vector lanes.
			std::uint64_t level_bytes(
			    const variable_declaration& result, std::size_t level ) const
			{
				std::uint64_t bytes = std::uint64_t{ result.type.bits / 8u }
				    * std::max<std::uint8_t>( result.vector, 1 );
				for ( auto index = level + 1; index < extents_.size(); ++index )
				{
					bytes *= extents_[ index ];
				}
				return bytes;
			}

			// ISA 5.4.4: generic(var) requires a preceding .global or .const
			// declaration, including those in the current function.
			bool address_element(
			    variable_declaration& result, initializer_address& value )
			{
				const auto start = current_.span.offset;
				token target;
				const bool generic = current_.text == "generic";
				if ( generic )
				{
					auto next = input_.peek();
					if ( !next )
					{
						failure_ = std::move( next.error() );
						return false;
					}
					if ( next->kind != token_kind::left_paren )
					{
						return fail( current_.span, "expected 'generic('" );
					}
					if ( !advance() || !advance() || !name( target )
					    || !expect( token_kind::right_paren, "')'" ) )
					{
						return false;
					}
				}
				else if ( !name( target ) )
				{
					return false;
				}
				if ( target.text == result.name )
				{
					return fail( target.span,
					    "self-referencing address initializers are "
					    "unsupported: NVCC "
					    "rejects the circular initializer" );
				}
				const variable_declaration* variable = nullptr;
				const auto local
				    = depth_ != 0 ? symbols_.find( target.text ) : symbols_.end();
				const auto found = globals_.find( target.text );
				if ( local != symbols_.end() )
				{
					if ( local->second.kind != symbol_kind::variable )
					{
						return fail( target.span,
						    "symbol has the wrong operand kind" );
					}
					const auto index = local->second.index;
					const auto modules = entry_->module_variables;
					variable = index < modules
					    ? &module_->variables[ index ]
					    : &entry_->variables[ index - modules ];
					value.target = symbol_id{ index };
				}
				else if ( found == globals_.end() )
				{
					return fail( target.span,
					    "undefined symbol '" + std::string( target.text )
					        + "'" );
				}
				else if ( found->second.kind == module_symbol_kind::variable )
				{
					variable = &module_->variables[ found->second.index ];
					value.target = symbol_id{ found->second.index };
				}
				else if ( found->second.kind == module_symbol_kind::legacy_local
				    || found->second.kind == module_symbol_kind::legacy_register )
				{
					return fail( target.span,
					    "only .global and .const variables can be used in "
					    "initializers" );
				}
				else
				{
					if ( generic )
					{
						return fail( target.span,
						    "generic() applies only to variables" );
					}
					value.target = function_id{ found->second.index };
				}
				if ( variable )
				{
					if ( variable->space != memory_space::global
					    && variable->space != memory_space::constant )
					{
						return fail( target.span,
						    "only .global and .const variables can be used "
						    "in "
						    "initializers" );
					}
					if ( !generic )
					{
						return fail( target.span,
						    "non-generic variable addresses in "
						    "initializers are "
						    "unsupported: CUDA C++ initializers only "
						    "produce generic "
						    "addresses" );
					}
				}
				value.addend = 0;
				if ( current_.kind == token_kind::plus )
				{
					if ( std::holds_alternative<function_id>( value.target ) )
					{
						return fail( current_.span,
						    "function addresses cannot have an offset" );
					}
					if ( !advance() || !integer_expression( value.addend ) )
					{
						return false;
					}
				}
				value.span = { start, previous_end_ - start };
				return true;
			}

			// CUDA C++ can only emit all eight address bytes in order (a packed
			// pointer). Masked integer expressions are plain initializers (PTX 7.3).
			bool mask_element( variable_declaration& result )
			{
				const auto mask_span = current_.span;
				std::uint64_t mask{};
				if ( !unsigned_literal( mask )
				    || !expect( token_kind::left_paren, "'('" ) )
				{
					return false;
				}
				unsigned byte = 0;
				while ( byte < 8 && mask != std::uint64_t{ 0xff } << ( byte * 8 ) )
				{
					++byte;
				}
				if ( byte == 8 )
				{
					return fail( mask_span, "unsupported mask() value" );
				}
				if ( result.type.kind != type_class::unsigned_integer
				    || result.type.bits != 8 )
				{
					return fail( mask_span,
					    "mask() initializers require a .u8 variable" );
				}
				if ( current_.kind != token_kind::identifier
				    || current_.text == "WARP_SZ" )
				{
					const auto expression_span = current_.span;
					std::uint64_t value{};
					if ( !integer_expression( value )
					    || !expect( token_kind::right_paren, "')'" ) )
					{
						return false;
					}
					if ( pending_mask_ )
					{
						return fail( pending_mask_->span,
						    "address bytes must cover one address in "
						    "ascending order: "
						    "CUDA C++ cannot spell partial addresses" );
					}
					const auto& header = module_->header;
					if ( std::pair( header.version_major, header.version_minor )
					    < std::pair( 7u, 3u ) )
					{
						return fail( expression_span,
						    "mask() of integer expressions requires PTX "
						    "7.3 or newer" );
					}
					result.initializer.push_back(
					    static_cast<std::uint8_t>( value >> ( byte * 8 ) ) );
					return true;
				}
				initializer_address value;
				if ( !address_element( result, value )
				    || !expect( token_kind::right_paren, "')'" ) )
				{
					return false;
				}
				value.masked = true;
				value.span = { mask_span.offset, previous_end_ - mask_span.offset };
				const auto partial = [ & ]
				{
					return fail( value.span,
					    "address bytes must cover one address in ascending "
					    "order: "
					    "CUDA C++ cannot spell partial addresses" );
				};
				if ( byte == 0 )
				{
					if ( pending_mask_ )
					{
						return partial();
					}
					value.offset = result.initializer.size();
					pending_mask_ = value;
				}
				else if ( !pending_mask_ || pending_mask_->target != value.target
				    || pending_mask_->addend != value.addend
				    || result.initializer.size() != pending_mask_->offset + byte )
				{
					return partial();
				}
				result.initializer.push_back( 0 );
				if ( byte == 7 )
				{
					pending_mask_->span.length = value.span.offset
					    + value.span.length - pending_mask_->span.offset;
					result.addresses.push_back( *pending_mask_ );
					pending_mask_.reset();
				}
				return true;
			}

			bool initializer_element( variable_declaration& result )
			{
				if ( pending_mask_ && current_.kind != token_kind::integer )
				{
					return fail( pending_mask_->span,
					    "address bytes must cover one address in ascending "
					    "order: "
					    "CUDA C++ cannot spell partial addresses" );
				}
				if ( current_.kind == token_kind::identifier
				    && current_.text != "WARP_SZ" )
				{
					// ptxas: other address types fail with "Initial value type mismatch";
					// a truncated `.u32` address has no constant CUDA C++ spelling.
					if ( result.type.kind != type_class::unsigned_integer
					    || result.type.bits != 64 )
					{
						return fail( current_.span,
						    "address initializers require a .u64 "
						    "variable" );
					}
					initializer_address value;
					value.offset = result.initializer.size();
					if ( !address_element( result, value ) )
					{
						return false;
					}
					result.addresses.push_back( value );
					result.initializer.resize( result.initializer.size() + 8 );
					return true;
				}
				if ( current_.kind == token_kind::left_brace )
				{
					return fail(
					    current_.span, "nested initializers are unsupported" );
				}
				if ( current_.kind == token_kind::integer )
				{
					auto next = input_.peek();
					if ( !next )
					{
						failure_ = std::move( next.error() );
						return false;
					}
					if ( next->kind == token_kind::left_paren )
					{
						return mask_element( result );
					}
				}
				if ( pending_mask_ )
				{
					return fail( pending_mask_->span,
					    "address bytes must cover one address in ascending "
					    "order: "
					    "CUDA C++ cannot spell partial addresses" );
				}
				operand parsed;
				if ( !literal( parsed ) )
				{
					return false;
				}
				const auto [ value, kind ] = std::get<immediate>( parsed.value );
				const auto type = result.type;
				std::uint64_t bits = value;
				if ( type.kind == type_class::brain_float
				    || type.kind == type_class::half_pair
				    || type.kind == type_class::brain_float_pair )
				{
					return fail( parsed.span,
					    "bf16 and packed half-precision variables cannot have "
					    "initializers" );
				}
				if ( type.kind == type_class::floating_point )
				{
					// ISA 5.4.4 and ptxas: "No initial value is allowed for .f16 type".
					if ( type.bits == 16 )
					{
						return fail( parsed.span,
						    "16-bit floating-point variables cannot have "
						    "initializers" );
					}
					if ( kind == literal_kind::integer )
					{
						return fail( parsed.span,
						    "expected a floating-point initializer" );
					}
					if ( type.bits == 32
					    && kind == literal_kind::double_precision )
					{
						bits = round_to_single( value );
					}
					else if ( type.bits == 64
					    && kind == literal_kind::single_precision_bits )
					{
						return fail( parsed.span,
						    "single-precision hexadecimal literal is "
						    "ambiguous in a "
						    ".f64 context" );
					}
				}
				else if ( kind != literal_kind::integer )
				{
					const unsigned literal_bits
					    = kind == literal_kind::single_precision_bits ? 32 : 64;
					if ( type.kind != type_class::bit
					    || type.bits != literal_bits )
					{
						return fail( parsed.span,
						    "floating-point literal does not match the "
						    "variable "
						    "type" );
					}
				}
				else if ( type.bits < 64 && ( value >> type.bits ) != 0
				    && ( value >> ( type.bits - 1 ) )
				        != ( ~std::uint64_t{} >> ( type.bits - 1 ) ) )
				{
					return fail( parsed.span,
					    "initializer does not fit in "
					        + std::to_string( type.bits ) + " bits" );
				}
				for ( unsigned byte = 0; byte < type.bits / 8u; ++byte )
				{
					result.initializer.push_back(
					    static_cast<std::uint8_t>( bits >> ( byte * 8 ) ) );
				}
				return true;
			}

			// Only the outer list may be short. ISA 5.4.4 zero-pads short inner
			// lists, but ptxas 13.5 packs them back to back on sm_120.
			bool initializer_level( variable_declaration& result, std::size_t level,
			    std::uint64_t& elements )
			{
				const bool lanes = level == extents_.size() && result.vector != 0;
				if ( level > extents_.size()
				    || ( level == extents_.size() && !lanes ) )
				{
					return initializer_element( result );
				}
				const auto start = current_.span.offset;
				if ( !expect( token_kind::left_brace, "'{'" ) )
				{
					return false;
				}
				const std::uint64_t extent
				    = lanes ? result.vector : extents_[ level ];
				elements = 0;
				if ( current_.kind != token_kind::right_brace )
				{
					for ( ;; )
					{
						const auto element_span = current_.span;
						if ( extent != 0 && elements == extent )
						{
							return fail( element_span,
							    "too many initializer elements" );
						}
						std::uint64_t nested{};
						if ( !initializer_level(
						         result, level + 1, nested ) )
						{
							return false;
						}
						++elements;
						if ( current_.kind != token_kind::comma )
						{
							break;
						}
						if ( !advance() )
						{
							return false;
						}
					}
				}
				const auto end = current_.span.offset + current_.span.length;
				if ( !expect( token_kind::right_brace, "'}'" ) )
				{
					return false;
				}
				if ( lanes && elements != result.vector )
				{
					return fail( { start, end - start },
					    "expected " + std::to_string( result.vector )
					        + " vector initializer elements" );
				}
				if ( level != 0 && elements != extent )
				{
					return fail( { start, end - start },
					    "incomplete nested initializer lists are unsupported: "
					    "ptxas packs "
					    "their elements without the ISA's zero padding" );
				}
				return true;
			}

			bool parse_initializer( variable_declaration& result )
			{
				std::uint64_t elements{};
				pending_mask_.reset();
				if ( !initializer_level( result, 0, elements ) )
				{
					return false;
				}
				if ( pending_mask_ )
				{
					return fail( pending_mask_->span,
					    "address bytes must cover one address in ascending "
					    "order: "
					    "CUDA C++ cannot spell partial addresses" );
				}
				if ( !extents_.empty() && extents_.front() == 0 )
				{
					result.count = elements * level_bytes( result, 0 )
					    / ( result.type.bits / 8u );
				}
				return true;
			}

			static std::optional<memory_space> variable_space( std::string_view text )
			{
				if ( text == ".global" )
				{
					return memory_space::global;
				}
				if ( text == ".shared" )
				{
					return memory_space::shared;
				}
				if ( text == ".local" )
				{
					return memory_space::local;
				}
				if ( text == ".const" )
				{
					return memory_space::constant;
				}
				if ( text == ".param" )
				{
					return memory_space::param;
				}
				return std::nullopt;
			}

			bool check_linkage( linkage kind, source_span span, memory_space space )
			{
				const bool module_scope = depth_ == 0;
				bool allowed = true;
				switch ( kind )
				{
				case linkage::none:
					break;
				case linkage::visible:
				case linkage::weak:
					allowed = module_scope
					    && ( space == memory_space::global
					        || space == memory_space::constant
					        || space == memory_space::shared );
					break;
				case linkage::common:
					allowed = module_scope && space == memory_space::global;
					break;
				// ISA 11.7.1: external `.global`/`.const` variables are defined by another
				// module; external `.shared` ones are dynamically sized.
				case linkage::external:
					allowed = space == memory_space::shared
					    || ( module_scope
					        && ( space == memory_space::global
					            || space == memory_space::constant ) );
					break;
				}
				return allowed
				    || fail( span, "unsupported linkage for this variable" );
			}

			// ISA 5.4.8: the UUID halves are specified high first.
			bool variable_attributes( variable_declaration& prefix )
			{
				prefix.attribute_span = current_.span;
				if ( !advance() || !expect( token_kind::left_paren, "'('" ) )
				{
					return false;
				}
				for ( ;; )
				{
					const bool managed = current_.text == ".managed";
					if ( !managed && current_.text != ".unified" )
					{
						return fail( current_.span,
						    "expected .managed or .unified" );
					}
					if ( managed ? prefix.managed : prefix.unified.has_value() )
					{
						return fail( current_.span,
						    managed ? "duplicate .managed attribute"
						            : "duplicate .unified attribute" );
					}
					if ( prefix.managed || prefix.unified )
					{
						return fail( current_.span,
						    "cannot combine .managed and .unified "
						    "attributes" );
					}
					if ( !advance() )
					{
						return false;
					}
					prefix.managed = managed;
					if ( !managed )
					{
						auto& uuid = prefix.unified.emplace();
						if ( !expect( token_kind::left_paren, "'('" )
						    || !unsigned_literal( uuid[ 0 ] )
						    || !expect( token_kind::comma, "','" )
						    || !unsigned_literal( uuid[ 1 ] )
						    || !expect( token_kind::right_paren, "')'" ) )
						{
							return false;
						}
					}
					if ( current_.kind != token_kind::comma )
					{
						return expect( token_kind::right_paren, "')'" );
					}
					if ( !advance() )
					{
						return false;
					}
				}
			}

			static constexpr auto legacy_function_error
			    = "module-scope .local and .reg storage is unsupported with device "
			      "functions";

			bool parse_variables( linkage kind, source_span linkage_span )
			{
				const auto space_token = current_;
				const auto space = *variable_space( space_token.text );
				const bool module_scope = depth_ == 0;
				if ( module_scope
				    && ( ( space == memory_space::local
				             && module_->header.version_major >= 3 )
				        || space == memory_space::param ) )
				{
					return fail( space_token.span,
					    "module-scope " + std::string( space_token.text )
					        + " variables are unsupported" );
				}
				if ( module_scope && space == memory_space::local && has_function_ )
				{
					return fail( space_token.span, legacy_function_error );
				}
				if ( !check_linkage( kind, linkage_span, space ) || !advance() )
				{
					return false;
				}
				variable_declaration prefix;
				prefix.space = space;
				prefix.external = kind == linkage::external;
				prefix.linkage = kind;
				prefix.linkage_span = linkage_span;
				if ( ( current_.text == ".attribute"
				         && !variable_attributes( prefix ) )
				    || !variable_prefix( prefix ) )
				{
					return false;
				}
				if ( prefix.vector != 0 && space == memory_space::param )
				{
					return fail( space_token.span,
					    "vector .param variables are unsupported" );
				}
				for ( ;; )
				{
					variable_declaration value = prefix;
					bool unsized{};
					if ( !variable_name( value, unsized ) )
					{
						return false;
					}
					if ( current_.kind == token_kind::equals )
					{
						if ( value.external )
						{
							return fail( current_.span,
							    "external variables cannot have "
							    "initializers" );
						}
						if ( space != memory_space::global
						    && space != memory_space::constant )
						{
							return fail( current_.span,
							    "initializers are only supported for "
							    ".global and "
							    ".const variables" );
						}
						// The driver JIT leaves the upper 64 bits indeterminate.
						if ( value.type.bits == 128 )
						{
							return fail( current_.span,
							    "'.b128' initializers are "
							    "unsupported" );
						}
						if ( !advance() || !parse_initializer( value ) )
						{
							return false;
						}
						unsized = false;
					}
					value.unsized = unsized;
					if ( space == memory_space::shared
					    && value.external != unsized )
					{
						return fail( value.span,
						    value.external
						        ? "external .shared variables must be "
						          "unsized arrays"
						        : "array size is required" );
					}
					if ( unsized && !value.external )
					{
						return fail( value.span, "array size is required" );
					}
					if ( !declare_variable( std::move( value ) ) )
					{
						return false;
					}
					if ( current_.kind != token_kind::comma )
					{
						break;
					}
					if ( !advance() )
					{
						return false;
					}
				}
				return expect( token_kind::semicolon, "';'" );
			}

			bool declare_variable( variable_declaration value )
			{
				if ( depth_ == 0 )
				{
					const bool local = value.space == memory_space::local;
					auto& variables
					    = local ? legacy_locals_ : module_->variables;
					if ( !declare_global( value.name, value.span,
					         { local ? module_symbol_kind::legacy_local
					                 : module_symbol_kind::variable,
					             static_cast<std::uint32_t>(
					                 variables.size() ) } ) )
					{
						return false;
					}
					variables.push_back( std::move( value ) );
					return true;
				}
				if ( !declare( value.name, value.span, symbol_kind::variable,
				         entry_->module_variables + entry_->variables.size() ) )
				{
					return false;
				}
				entry_->variables.push_back( std::move( value ) );
				return true;
			}

			bool declare_global(
			    std::string_view value, source_span span, module_symbol symbol )
			{
				if ( !globals_.emplace( value, symbol ).second )
				{
					return fail( span,
					    symbol.kind == module_symbol_kind::kernel
					        ? "duplicate entry name"
					        : "duplicate symbol '" + std::string( value )
					            + "'" );
				}
				return true;
			}

			// ISA 5.4.2: a vector register declares one scalar register per lane.
			bool register_type( scalar_type& type, std::uint8_t& lanes, bool parameter )
			{
				if ( !advance() )
				{
					return false;
				}
				lanes = 1;
				const auto vector_span = current_.span;
				if ( current_.kind == token_kind::identifier
				    && ( current_.text == ".v2" || current_.text == ".v4" ) )
				{
					lanes = current_.text == ".v2" ? 2 : 4;
					if ( !advance() )
					{
						return false;
					}
				}
				if ( !declaration_type( type, parameter ) )
				{
					return false;
				}
				if ( lanes > 1 && type.kind == type_class::predicate )
				{
					return fail(
					    vector_span, "predicate registers cannot be vectors" );
				}
				if ( type.bits * lanes > 128 )
				{
					return fail(
					    vector_span, "vectors cannot exceed 128 bits" );
				}
				if ( parameter && lanes > 1 && type.bits * lanes < 32 )
				{
					return fail( vector_span,
					    "register parameters must be at least 32 bits" );
				}
				return true;
			}

			bool declare_register( std::string name, source_span span, scalar_type type,
			    std::uint8_t lanes )
			{
				auto& registers
				    = depth_ == 0 ? legacy_registers_ : entry_->registers;
				if ( depth_ == 0 )
				{
					const std::uint8_t vector = lanes > 1 ? lanes : 0;
					if ( !declare_global( name, span,
					         { module_symbol_kind::legacy_register,
					             static_cast<std::uint32_t>( registers.size() ),
					             vector } ) )
					{
						return false;
					}
				}
				else if ( !declare( name, span,
				              lanes > 1 ? symbol_kind::vector_register
				                        : symbol_kind::reg,
				              registers.size(), lanes ) )
				{
					return false;
				}
				if ( lanes == 1 )
				{
					registers.push_back( { std::move( name ), span, type } );
					return true;
				}
				for ( std::uint8_t lane = 0; lane < lanes; ++lane )
				{
					registers.push_back(
					    { name + '.' + "xyzw"[ lane ], span, type } );
				}
				return true;
			}

			bool parse_registers()
			{
				scalar_type type;
				std::uint8_t lanes{};
				if ( !register_type( type, lanes, false ) )
				{
					return false;
				}
				const auto& registers
				    = depth_ == 0 ? legacy_registers_ : entry_->registers;
				for ( ;; )
				{
					token value;
					if ( !name( value ) )
					{
						return false;
					}
					bool bank = current_.kind == token_kind::less;
					std::uint64_t count = 1;
					if ( bank )
					{
						if ( !advance() )
						{
							return false;
						}
						const auto count_span = current_.span;
						if ( !unsigned_literal( count ) )
						{
							return false;
						}
						if ( count == 0
						    || count > ( std::numeric_limits<
						                     std::uint32_t>::max()
						                   - registers.size() )
						            / lanes )
						{
							return fail( count_span,
							    "register bank size is out of range" );
						}
						if ( !expect( token_kind::greater, "'>'" ) )
						{
							return false;
						}
					}
					for ( std::uint64_t index = 0; index < count; ++index )
					{
						std::string expanded( value.text );
						if ( bank )
						{
							expanded += std::to_string( index );
						}
						if ( !declare_register( std::move( expanded ),
						         value.span, type, lanes ) )
						{
							return false;
						}
					}
					if ( current_.kind != token_kind::comma )
					{
						break;
					}
					if ( !advance() )
					{
						return false;
					}
				}
				return expect( token_kind::semicolon, "';'" );
			}

			bool label( label_operand& result, decode::label_locator locate ) override
			{
				token target;
				if ( !name( target ) )
				{
					return false;
				}
				labels_.push_back(
				    { entry_->instructions.size() - 1, target, locate } );
				result.span = target.span;
				return true;
			}

			bool parse_statement()
			{
				std::optional<predicate_guard> predicate;
				const auto start = current_.span.offset;
				if ( current_.kind == token_kind::at )
				{
					predicate_guard guard;
					if ( !advance() )
					{
						return false;
					}
					if ( current_.kind == token_kind::bang )
					{
						guard.negated = true;
						if ( !advance() )
						{
							return false;
						}
					}
					if ( !reg( guard.predicate ) )
					{
						return false;
					}
					predicate = guard;
				}
				if ( current_.kind != token_kind::identifier )
				{
					return fail(
					    current_.span, "expected an instruction or label" );
				}
				const auto opcode = current_;
				if ( !advance() )
				{
					return false;
				}
				if ( current_.kind == token_kind::colon && !predicate )
				{
					if ( opcode.text.find( '.' ) != std::string_view::npos
					    || opcode.text == "WARP_SZ" )
					{
						return fail( opcode.span, "expected a label name" );
					}
					const auto found = symbols_.find( opcode.text );
					if ( found != symbols_.end() && found->second.depth != 0 )
					{
						return fail( opcode.span,
						    "duplicate symbol '"
						        + std::string( opcode.text ) + "'" );
					}
					if ( !advance() )
					{
						return false;
					}
					auto kind = symbol_kind::label;
					auto index = entry_->labels.size();
					if ( current_.kind == token_kind::identifier )
					{
						if ( current_.text == ".callprototype" )
						{
							kind = symbol_kind::prototype;
							index = entry_->prototypes.size();
						}
						else if ( current_.text == ".calltargets" )
						{
							kind = symbol_kind::call_targets;
							index = entry_->call_targets.size();
						}
						else if ( current_.text == ".branchtargets" )
						{
							kind = symbol_kind::branch_targets;
							index = entry_->branch_targets.size();
						}
					}
					const symbol declared{
					    kind, static_cast<std::uint32_t>( index ), 1 };
					if ( found == symbols_.end() )
					{
						symbols_.emplace( opcode.text, declared );
					}
					else
					{
						found->second = declared;
					}
					switch ( kind )
					{
					case symbol_kind::prototype:
						return parse_prototype( opcode );
					case symbol_kind::call_targets:
						return parse_call_targets( opcode );
					case symbol_kind::branch_targets:
						return parse_branch_targets( opcode );
					default:
						break;
					}
					entry_->labels.push_back( { std::string( opcode.text ),
					    opcode.span, entry_->instructions.size() } );
					block_pragmas_ = {};
					return true;
				}
				auto& value = entry_->instructions.emplace_back();
				value.guard = predicate;
				value.opcode_span = opcode.span;
				element_operands_ = element_operands( opcode.text );
				const bool decoded
				    = decode_instruction( opcode, *this, value.operation );
				element_operands_ = element_use::none;
				if ( !decoded )
				{
					return false;
				}
				value.span = {
				    start, current_.span.offset + current_.span.length - start };
				if ( !expect( token_kind::semicolon, "';'" ) )
				{
					return false;
				}
				if ( ( block_pragmas_.frequency || block_pragmas_.nounroll )
				    && ( std::holds_alternative<branch>( value.operation )
				        || std::holds_alternative<indexed_branch>( value.operation )
				        || std::holds_alternative<return_instruction>(
				            value.operation )
				        || std::holds_alternative<exit_thread>(
				            value.operation ) ) )
				{
					block_pragmas_ = {};
				}
				return true;
			}

			// `name: .callprototype {(results)} _ (parameters) {.noreturn};`
			bool parse_prototype( const token& label_name )
			{
				call_prototype value{
				    std::string( label_name.text ), label_name.span, {}, {} };
				if ( !advance() )
				{
					return false;
				}
				if ( current_.kind == token_kind::left_paren
				    && !prototype_parameters( value.results ) )
				{
					return false;
				}
				if ( current_.kind != token_kind::sink )
				{
					return fail( current_.span, "expected '_'" );
				}
				if ( !advance() || !prototype_parameters( value.parameters ) )
				{
					return false;
				}
				// .noreturn only promises that calls do not return; ignoring it is exact.
				if ( current_.kind == token_kind::identifier
				    && current_.text == ".noreturn" && !advance() )
				{
					return false;
				}
				entry_->prototypes.push_back( std::move( value ) );
				return expect( token_kind::semicolon, "';'" );
			}

			bool prototype_parameters( std::vector<parameter_declaration>& result )
			{
				if ( !expect( token_kind::left_paren, "'('" ) )
				{
					return false;
				}
				if ( current_.kind == token_kind::right_paren )
				{
					return advance();
				}
				for ( ;; )
				{
					variable_declaration declared;
					if ( !callable_parameter( result.emplace_back(), declared,
					         parameter_role::prototype ) )
					{
						return false;
					}
					if ( current_.kind == token_kind::right_paren )
					{
						return advance();
					}
					if ( !comma() )
					{
						return false;
					}
				}
			}

			template <typename Add> bool name_list( Add add )
			{
				if ( !advance() )
				{
					return false;
				}
				for ( ;; )
				{
					token value;
					if ( !name( value ) || !add( value ) )
					{
						return false;
					}
					if ( current_.kind != token_kind::comma )
					{
						return expect( token_kind::semicolon, "';'" );
					}
					if ( !advance() )
					{
						return false;
					}
				}
			}

			bool parse_call_targets( const token& label_name )
			{
				call_target_list value{
				    std::string( label_name.text ), label_name.span, {}, {} };
				if ( !name_list(
				         [ & ]( const token& target )
				         {
					         const auto found = globals_.find( target.text );
					         if ( found == globals_.end() )
					         {
						         return fail( target.span,
						             "undefined symbol '"
						                 + std::string( target.text )
						                 + "'" );
					         }
					         if ( found->second.kind
					             != module_symbol_kind::function )
					         {
						         return fail( target.span,
						             "symbol has the wrong operand kind" );
					         }
					         value.functions.push_back(
					             { found->second.index } );
					         value.function_spans.push_back( target.span );
					         return true;
				         } ) )
				{
					return false;
				}
				entry_->call_targets.push_back( std::move( value ) );
				return true;
			}

			bool parse_branch_targets( const token& label_name )
			{
				const auto list = entry_->branch_targets.size();
				auto& value
				    = entry_->branch_targets.emplace_back( branch_target_list{
				        std::string( label_name.text ), label_name.span, {} } );
				return name_list(
				    [ & ]( const token& target )
				    {
					    pending_targets_.push_back(
					        { list, value.labels.size(), target } );
					    value.labels.push_back( { {}, target.span } );
					    return true;
				    } );
			}

			bool directive_reference( source_span& span ) override
			{
				token value;
				if ( !name( value ) )
				{
					return false;
				}
				const auto found = symbols_.find( value.text );
				directives_.push_back( { entry_->instructions.size() - 1, value,
				    found == symbols_.end() ? std::nullopt
				                            : std::optional{ found->second } } );
				span = value.span;
				return true;
			}

			bool parse_module_item()
			{
				const auto start = current_.span.offset;
				if ( current_.kind == token_kind::identifier )
				{
					if ( current_.text == ".file" )
					{
						return parse_file();
					}
					if ( current_.text == ".section" )
					{
						return parse_section();
					}
					if ( current_.text == ".nv_intermediate_source_section" )
					{
						return parse_intermediate_section();
					}
					if ( current_.text == ".pragma" )
					{
						return parse_pragma();
					}
				}
				auto kind = linkage::none;
				source_span linkage_span{};
				constexpr std::pair<std::string_view, linkage> linkages[]{
				    { ".visible", linkage::visible }, { ".weak", linkage::weak },
				    { ".extern", linkage::external },
				    { ".common", linkage::common } };
				for ( const auto& [ text, value ] : linkages )
				{
					if ( current_.kind == token_kind::identifier
					    && current_.text == text )
					{
						kind = value;
						linkage_span = current_.span;
						if ( !advance() )
						{
							return false;
						}
						break;
					}
				}
				if ( current_.kind == token_kind::identifier
				    && current_.text == ".entry" )
				{
					// The driver finds kernels by name even without explicit linkage (sm_120).
					if ( kind != linkage::visible && kind != linkage::none )
					{
						return fail( linkage_span, "expected .visible" );
					}
					return parse_callable(
					    entry_kind::kernel, kind, linkage_span, start );
				}
				if ( current_.kind == token_kind::identifier
				    && current_.text == ".func" )
				{
					if ( kind == linkage::common )
					{
						return fail( linkage_span,
						    "unsupported linkage for this function" );
					}
					if ( !legacy_registers_.empty() || !legacy_locals_.empty() )
					{
						return fail( current_.span, legacy_function_error );
					}
					has_function_ = true;
					return parse_callable(
					    entry_kind::function, kind, linkage_span, start );
				}
				if ( current_.kind == token_kind::identifier
				    && current_.text == ".reg" && module_->header.version_major < 3
				    && kind == linkage::none )
				{
					if ( has_function_ )
					{
						return fail( current_.span, legacy_function_error );
					}
					return parse_registers();
				}
				if ( current_.kind == token_kind::identifier
				    && variable_space( current_.text ) )
				{
					return parse_variables( kind, linkage_span );
				}
				return fail( current_.span,
				    "expected an entry, function, or variable declaration" );
			}

			void begin_entry( entry& value )
			{
				entry_ = &value;
				entry_nounroll_ = false;
				block_pragmas_ = {};
				symbols_.clear();
				labels_.clear();
				directives_.clear();
				pending_targets_.clear();
				shadowed_.clear();
				scopes_.clear();
				for ( std::uint32_t index = 0; index < value.module_variables;
				    ++index )
				{
					symbols_.emplace( module_->variables[ index ].name,
					    symbol{ symbol_kind::variable, index, 0 } );
				}
				// ISA 5.1.1, 5.1.5: pre-3.0 module registers and locals disable
				// the ABI. Without device calls, each kernel can own its own copy.
				// Bind at depth zero so formals and body declarations can shadow it.
				value.variables = legacy_locals_;
				for ( std::uint32_t index = 0; index < value.variables.size();
				    ++index )
				{
					symbols_.emplace( value.variables[ index ].name,
					    symbol{ symbol_kind::variable,
					        value.module_variables + index, 0 } );
				}
				if ( !legacy_registers_.empty() )
				{
					value.registers = legacy_registers_;
					for ( const auto& [ name, binding ] : globals_ )
					{
						if ( binding.kind
						    == module_symbol_kind::legacy_register )
						{
							symbols_.emplace( name,
							    symbol{ binding.lanes
							            ? symbol_kind::vector_register
							            : symbol_kind::reg,
							        binding.index, 0, binding.lanes } );
						}
					}
				}
				depth_ = 1;
			}

			bool function_return( entry& value )
			{
				if ( !advance() )
				{
					return false;
				}
				for ( ;; )
				{
					parameter_declaration result;
					variable_declaration declared;
					if ( !callable_parameter(
					         result, declared, parameter_role::result ) )
					{
						return false;
					}
					if ( result.reg )
					{
						if ( !declare_register_parameter( result ) )
						{
							return false;
						}
					}
					else
					{
						if ( !declare( declared.name, declared.span,
						         symbol_kind::variable,
						         value.module_variables
						             + value.variables.size() ) )
						{
							return false;
						}
						value.variables.push_back( std::move( declared ) );
					}
					value.results.push_back( std::move( result ) );
					if ( current_.kind == token_kind::right_paren )
					{
						return advance();
					}
					if ( !comma() )
					{
						return false;
					}
				}
			}

			static bool same_parameters( std::span<const parameter_declaration> left,
			    std::span<const parameter_declaration> right )
			{
				return std::ranges::equal( left, right,
				    []( const parameter_declaration& a,
				        const parameter_declaration& b )
				    {
					    return a.reg == b.reg && a.type.kind == b.type.kind
					        && a.type.bits == b.type.bits && a.count == b.count
					        && a.lanes == b.lanes && a.variadic == b.variadic
					        && ( !a.variadic || a.alignment == b.alignment );
				    } );
			}

			static bool same_signature( const entry& left, const entry& right )
			{
				if ( !left.parameters.empty() && left.parameters.back().variadic
				    && ( left.linkage == linkage::external )
				        != ( right.linkage == linkage::external ) )
				{
					return false;
				}
				return same_parameters( left.results, right.results )
				    && same_parameters( left.parameters, right.parameters );
			}

			// Register before parsing the body for recursion. Reuse the prototype's index.
			bool register_entry( entry& value, std::size_t& index )
			{
				const auto found = globals_.find( value.name );
				if ( found == globals_.end() )
				{
					index = module_->entries.size();
					globals_.emplace( value.name,
					    module_symbol{ value.kind == entry_kind::kernel
					            ? module_symbol_kind::kernel
					            : module_symbol_kind::function,
					        static_cast<std::uint32_t>( index ) } );
					module_->entries.push_back( std::move( value ) );
					return true;
				}
				if ( value.kind == entry_kind::function
				    && found->second.kind == module_symbol_kind::function )
				{
					index = found->second.index;
					auto& previous = module_->entries[ index ];
					if ( !same_signature( previous, value ) )
					{
						return fail( value.name_span,
						    "function definition does not match its "
						    "declaration" );
					}
					if ( previous.defined && value.defined )
					{
						return fail( value.name_span,
						    "duplicate symbol '" + value.name + "'" );
					}
					if ( value.defined )
					{
						previous = std::move( value );
					}
					return true;
				}
				return fail( value.name_span,
				    value.kind == entry_kind::kernel
				            && found->second.kind == module_symbol_kind::kernel
				        ? "duplicate entry name"
				        : "duplicate symbol '" + value.name + "'" );
			}

			bool parse_body()
			{
				for ( ;; )
				{
					if ( current_.kind == token_kind::right_brace )
					{
						if ( depth_ == 1 )
						{
							return true;
						}
						close_scope();
						if ( !advance() )
						{
							return false;
						}
					}
					else if ( current_.kind == token_kind::left_brace )
					{
						open_scope();
						if ( !advance() )
						{
							return false;
						}
					}
					else if ( current_.kind == token_kind::identifier
					    && current_.text == ".reg" )
					{
						if ( !parse_registers() )
						{
							return false;
						}
					}
					else if ( current_.kind == token_kind::identifier
					    && current_.text == ".extern" )
					{
						const auto linkage_span = current_.span;
						if ( !advance() )
						{
							return false;
						}
						if ( !variable_space( current_.text ) )
						{
							return fail( current_.span,
							    "expected a state space" );
						}
						if ( !parse_variables(
						         linkage::external, linkage_span ) )
						{
							return false;
						}
					}
					else if ( current_.kind == token_kind::identifier
					    && variable_space( current_.text ) )
					{
						if ( !parse_variables( linkage::none, {} ) )
						{
							return false;
						}
					}
					else if ( current_.kind == token_kind::identifier
					    && current_.text == ".loc" )
					{
						if ( !parse_location() )
						{
							return false;
						}
					}
					else if ( current_.text == ".loc_intermediate" )
					{
						return fail( current_.span,
						    ".loc_intermediate must immediately follow "
						    ".loc" );
					}
					else if ( current_.kind == token_kind::identifier
					    && current_.text == ".pragma" )
					{
						if ( !parse_pragma( true ) )
						{
							return false;
						}
					}
					else if ( !parse_statement() )
					{
						return false;
					}
				}
			}

			bool parse_callable( entry_kind kind, linkage linkage_directive,
			    source_span linkage_span, std::size_t start )
			{
				entry value;
				value.kind = kind;
				value.linkage = linkage_directive;
				value.linkage_span = linkage_span;
				const bool external = linkage_directive == linkage::external;
				value.module_variables
				    = static_cast<std::uint32_t>( module_->variables.size() );
				begin_entry( value );
				if ( !advance() )
				{
					return false;
				}
				if ( kind == entry_kind::function
				    && current_.kind == token_kind::left_paren
				    && !function_return( value ) )
				{
					return false;
				}
				token entry_name;
				if ( !name( entry_name ) )
				{
					return false;
				}
				value.name = entry_name.text;
				value.name_span = entry_name.span;
				if ( ( kind == entry_kind::kernel
				         || current_.kind == token_kind::left_paren )
				    && !parse_parameters( kind == entry_kind::function ) )
				{
					return false;
				}
				if ( !parse_performance( value.performance ) )
				{
					return false;
				}
				value.defined = kind == entry_kind::kernel
				    || current_.kind != token_kind::semicolon;
				// Forward declarations do not reach the entry lifter.
				if ( !value.defined && value.performance.blocks_are_clusters )
				{
					return fail( *value.performance.blocks_are_clusters,
					    "'.blocksareclusters' is only allowed on kernels" );
				}
				if ( external && value.defined )
				{
					return fail( entry_name.span,
					    "external functions cannot have a body" );
				}
				value.span = {
				    start, current_.span.offset + current_.span.length - start };
				const bool defined = value.defined;
				std::size_t index{};
				if ( !register_entry( value, index ) )
				{
					return false;
				}
				if ( !defined )
				{
					depth_ = 0;
					return advance();
				}
				entry_ = &module_->entries[ index ];
				if ( !expect( token_kind::left_brace, "'{'" ) || !parse_body() )
				{
					return false;
				}
				entry_->span = {
				    start, current_.span.offset + current_.span.length - start };
				for ( const auto& pending : labels_ )
				{
					auto& target = pending.locate(
					    entry_->instructions[ pending.instruction_index ]
					        .operation );
					if ( !lookup( pending.target, symbol_kind::label,
					         target.id.index ) )
					{
						return false;
					}
				}
				return resolve_directives() && advance_past_body();
			}

			bool advance_past_body()
			{
				depth_ = 0;
				return advance();
			}

			// ISA 9.7.14.5: flist can be the name of an initialized function
			// address array. Keep the storage intact for ordinary loads of fptr.
			bool add_call_table( symbol_id id, source_span use )
			{
				const auto& table = symbol_declaration( *module_, *entry_, id );
				if ( ( table.space != memory_space::global
				         && table.space != memory_space::constant )
				    || !table.array || table.multidimensional || table.vector != 0
				    || table.type.kind != type_class::unsigned_integer
				    || table.type.bits != 64 )
				{
					return fail( use,
					    "call table must be a one-dimensional .global or "
					    ".const "
					    ".u64 array" );
				}
				// Each .u64 initializer contributes at most one address, in order.
				// A literal or an implicit zero therefore leaves the list short.
				if ( table.count == 0 || table.addresses.size() != table.count )
				{
					return fail( use,
					    "call table must be fully initialized with device "
					    "function names" );
				}
				call_target_list list{ table.name, table.span, {}, {} };
				list.functions.reserve( table.addresses.size() );
				list.function_spans.reserve( table.addresses.size() );
				for ( const auto& address : table.addresses )
				{
					const auto* function
					    = std::get_if<function_id>( &address.target );
					if ( !function
					    || module_->entries[ function->index ].kind
					        != entry_kind::function )
					{
						return fail( address.span,
						    "expected a device function in call table" );
					}
					list.functions.push_back( *function );
					list.function_spans.push_back( address.span );
				}
				entry_->call_targets.push_back( std::move( list ) );
				return true;
			}

			// Definitions replace forward declarations in place. Only after the last
			// replacement can we attach the largest actual array to each unsized input.
			void resolve_variadic_extents()
			{
				for ( const auto& caller : module_->entries )
				{
					for ( const auto& instruction : caller.instructions )
					{
						const auto* op
						    = std::get_if<call>( &instruction.operation );
						if ( !op || op->signature || op->arguments.empty() )
						{
							continue;
						}
						const auto* id
						    = std::get_if<function_id>( &op->callee.value );
						if ( !id )
						{
							continue;
						}
						auto& parameters
						    = module_->entries[ id->index ].parameters;
						if ( parameters.size() != op->arguments.size()
						    || !parameters.back().variadic )
						{
							continue;
						}
						const auto* slot = std::get_if<symbol_id>(
						    &op->arguments.back().value );
						if ( !slot )
						{
							continue;
						}
						const auto& actual
						    = symbol_declaration( *module_, caller, *slot );
						if ( actual.space == memory_space::param
						    && actual.array )
						{
							auto& count = parameters.back().count;
							count = std::max(
							    count, variable_bytes( actual ) );
						}
					}
				}
			}

			bool resolve_directives()
			{
				for ( const auto& pending : pending_targets_ )
				{
					if ( !lookup( pending.target, symbol_kind::label,
					         entry_->branch_targets[ pending.list ]
					             .labels[ pending.element ]
					             .id.index ) )
					{
						return false;
					}
				}
				std::unordered_map<std::uint32_t, std::uint32_t> tables;
				for ( const auto& pending : directives_ )
				{
					auto& operation
					    = entry_->instructions[ pending.instruction_index ]
					          .operation;
					auto* value = std::get_if<call>( &operation );
					// Function-wide directive labels (including forward ones)
					// shadow module names, but not a nested binding at this use.
					const auto* found = value && pending.visible
					        && pending.visible->depth != 0
					    ? &*pending.visible
					    : find_symbol( pending.target );
					if ( !found )
					{
						return false;
					}
					if ( value && pending.visible && pending.visible->depth == 0
					    && found->kind != symbol_kind::prototype
					    && found->kind != symbol_kind::call_targets )
					{
						found = &*pending.visible;
					}
					if ( value && found->kind == symbol_kind::variable )
					{
						if ( !pending.visible )
						{
							return fail( pending.target.span,
							    "call table must be declared before "
							    "use" );
						}
						const auto [ table, inserted ]
						    = tables.try_emplace( found->index,
						        static_cast<std::uint32_t>(
						            entry_->call_targets.size() ) );
						if ( inserted
						    && !add_call_table(
						        { found->index }, pending.target.span ) )
						{
							return false;
						}
						value->signature->kind
						    = call_signature_kind::targets;
						value->signature->index = table->second;
					}
					else if ( value
					    && ( found->kind == symbol_kind::prototype
					        || found->kind == symbol_kind::call_targets ) )
					{
						value->signature->kind
						    = found->kind == symbol_kind::prototype
						    ? call_signature_kind::prototype
						    : call_signature_kind::targets;
						value->signature->index = found->index;
					}
					else if ( auto* branch_value
					    = std::get_if<indexed_branch>( &operation );
					    branch_value
					    && found->kind == symbol_kind::branch_targets )
					{
						branch_value->table = found->index;
					}
					else
					{
						return fail( pending.target.span,
						    "symbol has the wrong operand kind" );
					}
				}
				return true;
			}

			bool parse_performance( performance_directives& result )
			{
				bool language{};
				while ( current_.kind == token_kind::identifier
				    && current_.text.starts_with( '.' ) )
				{
					const auto directive = current_;
					const auto duplicate = [ & ]
					{
						return fail( directive.span,
						    "duplicate directive '"
						        + std::string( directive.text ) + "'" );
					};
					if ( directive.text == ".pragma" )
					{
						if ( !parse_pragma() )
						{
							return false;
						}
						continue;
					}
					if ( !advance() )
					{
						return false;
					}
					if ( directive.text == ".language" )
					{
						if ( std::exchange( language, true ) )
						{
							return duplicate();
						}
						if ( !module_->language )
						{
							module_->language = directive.span;
						}
						if ( !parse_languages() )
						{
							return false;
						}
					}
					else if ( directive.text == ".maxntid"
					    || directive.text == ".reqntid"
					    || directive.text == ".reqnctapercluster" )
					{
						auto& slot = directive.text == ".maxntid"
						    ? result.max_threads
						    : directive.text == ".reqntid"
						    ? result.required_threads
						    : result.cluster_shape;
						if ( slot )
						{
							return duplicate();
						}
						auto& value = slot.emplace();
						value.span = directive.span;
						value.value = { 1, 1, 1 };
						for ( std::size_t index = 0;; ++index )
						{
							if ( !directive_number(
							         value.value[ index ], true ) )
							{
								return false;
							}
							if ( index == 2
							    || current_.kind != token_kind::comma )
							{
								break;
							}
							if ( !advance() )
							{
								return false;
							}
						}
					}
					else if ( directive.text == ".minnctapersm"
					    || directive.text == ".maxnreg"
					    || directive.text == ".maxclusterrank" )
					{
						auto& slot = directive.text == ".minnctapersm"
						    ? result.min_blocks
						    : directive.text == ".maxnreg"
						    ? result.max_registers
						    : result.max_cluster_rank;
						if ( slot )
						{
							return duplicate();
						}
						auto& value = slot.emplace();
						value.span = directive.span;
						if ( !directive_number( value.value,
						         directive.text != ".minnctapersm" ) )
						{
							return false;
						}
					}
					else if ( directive.text == ".noreturn" )
					{
						if ( result.noreturn )
						{
							return duplicate();
						}
						result.noreturn = directive.span;
					}
					else if ( directive.text == ".explicitcluster"
					    || directive.text == ".blocksareclusters" )
					{
						auto& slot = directive.text == ".explicitcluster"
						    ? result.explicit_cluster
						    : result.blocks_are_clusters;
						if ( slot )
						{
							return duplicate();
						}
						slot = directive.span;
					}
					else
					{
						return fail( directive.span,
						    "unsupported directive '"
						        + std::string( directive.text ) + "'" );
					}
				}
				if ( language && current_.kind == token_kind::semicolon )
				{
					return fail(
					    current_.span, ".language requires a function body" );
				}
				return true;
			}

			// ISA 11.9.2: codes 1 and 2 are reserved but legal as numbers.
			bool parse_languages()
			{
				static constexpr std::string_view names[]{ "unknown", "ptx", "nvvm",
				    "cuda c++", "cuda c++ tile", "tile ir", "python-cutile",
				    "fortran", "optix" };
				for ( ;; )
				{
					const auto item = current_;
					if ( item.kind == token_kind::string )
					{
						const auto text
						    = item.text.substr( 1, item.text.size() - 2 );
						const auto matches
						    = [ text ]( std::string_view name )
						{
							return std::ranges::equal( text, name,
							    []( char ch, char lower )
							    {
								    return ( ch >= 'A' && ch <= 'Z'
								                   ? ch
								                       + ( 'a'
								                           - 'A' )
								                   : ch )
								        == lower;
							    } );
						};
						if ( !std::ranges::any_of( names, matches ) )
						{
							return fail(
							    item.span, "unknown source language" );
						}
						if ( !advance() )
						{
							return false;
						}
					}
					else if ( item.kind == token_kind::integer )
					{
						std::uint64_t code{};
						if ( !unsigned_literal( code ) )
						{
							return false;
						}
						if ( code > 10 )
						{
							return fail( item.span,
							    "language code is out of range" );
						}
					}
					else
					{
						return fail( item.span,
						    "expected a language string or integer code" );
					}
					if ( current_.kind != token_kind::comma )
					{
						return true;
					}
					if ( !advance() )
					{
						return false;
					}
				}
			}

			bool directive_number( std::uint32_t& result, bool positive )
			{
				const auto span = current_.span;
				std::uint64_t value{};
				if ( !unsigned_literal( value ) )
				{
					return false;
				}
				if ( value > std::numeric_limits<std::uint32_t>::max()
				    || ( positive && value == 0 ) )
				{
					return fail( span, "directive value is out of range" );
				}
				result = static_cast<std::uint32_t>( value );
				return true;
			}

			// A mask must immediately precede its load, with no intervening label or scope.
			bool masked_load( source_span span, std::uint32_t mask )
			{
				const auto invalid = [ & ]
				{
					return fail( span,
					    "used_bytes_mask requires an immediately "
					    "following global or generic ld" );
				};
				if ( current_.kind != token_kind::at
				    && ( current_.kind != token_kind::identifier
				        || !current_.text.starts_with( "ld." ) ) )
				{
					return invalid();
				}
				if ( !parse_statement() )
				{
					return false;
				}
				auto& op = entry_->instructions.back().operation;
				const auto bind = [ & ]( auto& value, unsigned lanes )
				{
					if ( value.uniform
					    || ( value.space != memory_space::global
					        && value.space != memory_space::generic ) )
					{
						return invalid();
					}
					if ( std::cmp_greater( std::bit_width( mask ),
					         lanes * value.type.bits / 8u ) )
					{
						return fail(
						    span, "used_bytes_mask exceeds load width" );
					}
					value.hints.used_bytes_mask = mask;
					if ( !entry_->used_bytes_mask )
					{
						entry_->used_bytes_mask = span;
					}
					return true;
				};
				if ( auto* value = std::get_if<load>( &op ) )
				{
					return bind( *value, 1 );
				}
				if ( auto* value = std::get_if<vector_load>( &op ) )
				{
					return bind( *value, value->destination.count );
				}
				return invalid();
			}

			// ISA 12.1-5. nounroll and frequency are block optimization hints;
			// neither is tied to a corresponding block in the generated C++.
			bool parse_pragma( bool statement = false )
			{
				auto& nounroll = statement ? block_pragmas_.nounroll
				    : depth_               ? entry_nounroll_
				                           : module_nounroll_;
				std::optional<directive_value<std::uint32_t>> mask;
				do
				{
					if ( !advance() )
					{
						return false;
					}
					if ( current_.kind != token_kind::string )
					{
						return fail(
						    current_.span, "expected a string literal" );
					}
					const auto span = current_.span;
					auto text
					    = current_.text.substr( 1, current_.text.size() - 2 );
					const auto name
					    = text.substr( 0, text.find_first_of( " \t" ) );
					text.remove_prefix( name.size() );
					const bool numeric
					    = name == "frequency" || name == "used_bytes_mask";
					const bool spilling = name == "enable_smem_spilling";
					if ( !numeric && !spilling && name != "mma_throughput"
					    && name != "nounroll" )
					{
						return fail( span, "unsupported pragma" );
					}
					if ( ( ( numeric || spilling ) && !statement )
					    || ( ( spilling || name == "mma_throughput" )
					        && ( !depth_
					            || entry_->kind != entry_kind::kernel ) ) )
					{
						return fail( span, "invalid pragma scope" );
					}
					std::uint64_t number{};
					if ( numeric )
					{
						text.remove_prefix( std::min( text.size(),
						    text.find_first_not_of( " \t" ) ) );
						const bool hex = text.starts_with( "0x" )
						    || text.starts_with( "0X" );
						if ( hex )
						{
							text.remove_prefix( 2 );
						}
						const auto end = text.data() + text.size();
						const auto parsed = std::from_chars(
						    text.data(), end, number, hex ? 16 : 10 );
						if ( parsed.ec != std::errc{} || parsed.ptr != end
						    || ( name == "used_bytes_mask"
						        && number > std::numeric_limits<
						               std::uint32_t>::max() ) )
						{
							return fail(
							    span, "invalid pragma argument" );
						}
					}
					else if ( !text.empty() )
					{
						return fail( span, "invalid pragma argument" );
					}
					if ( name == "nounroll" )
					{
						if ( std::exchange( nounroll, true ) )
						{
							return fail( span, "duplicate pragma" );
						}
						const auto& header = module_->header;
						if ( header.version_major < 2 )
						{
							return fail( span,
							    "'nounroll' requires PTX 2.0 or "
							    "newer" );
						}
					}
					else if ( name == "frequency" )
					{
						if ( std::exchange(
						         block_pragmas_.frequency, true ) )
						{
							return fail( span, "duplicate pragma" );
						}
						if ( !entry_->frequency )
						{
							entry_->frequency = span;
						}
					}
					else if ( name == "used_bytes_mask" )
					{
						if ( mask )
						{
							return fail( span, "duplicate pragma" );
						}
						mask.emplace(
						    static_cast<std::uint32_t>( number ), span );
					}
					else
					{
						auto& slot = spilling ? entry_->enable_smem_spilling
						                      : entry_->mma_throughput;
						if ( slot )
						{
							return fail( span, "duplicate pragma" );
						}
						slot = span;
					}
					if ( !advance() )
					{
						return false;
					}
				} while ( current_.kind == token_kind::comma );
				return expect( token_kind::semicolon, "';'" )
				    && ( !mask || masked_load( mask->span, mask->value ) );
			}

			bool parse_location()
			{
				if ( !advance() || !debug_numbers( 3 ) )
				{
					return false;
				}
				while ( current_.kind == token_kind::comma )
				{
					if ( !advance() )
					{
						return false;
					}
					const auto attribute = current_;
					if ( attribute.kind == token_kind::identifier
					    && attribute.text == "function_name" )
					{
						if ( !advance() || !debug_value() )
						{
							return false;
						}
					}
					else if ( attribute.kind == token_kind::identifier
					    && attribute.text == "inlined_at" )
					{
						if ( !advance() || !debug_numbers( 3 ) )
						{
							return false;
						}
					}
					else
					{
						return fail(
						    attribute.span, "unsupported .loc attribute" );
					}
				}
				if ( current_.text != ".loc_intermediate" )
				{
					return true;
				}
				const auto span = current_.span;
				if ( !module_->loc_intermediate )
				{
					module_->loc_intermediate = span;
				}
				if ( !advance() )
				{
					return false;
				}
				const auto file = current_.span;
				std::uint64_t index{};
				if ( !unsigned_literal( index ) || !debug_numbers( 2 ) )
				{
					return false;
				}
				debug_files_.try_emplace( index, file );
				if ( current_.kind == token_kind::comma )
				{
					return fail( current_.span,
					    ".loc_intermediate does not accept attributes" );
				}
				const auto next = current_.span;
				const auto count = entry_->instructions.size();
				if ( current_.kind == token_kind::at
				    || ( current_.kind == token_kind::identifier
				        && !current_.text.starts_with( '.' ) ) )
				{
					if ( !parse_statement() )
					{
						return false;
					}
					if ( entry_->instructions.size() != count )
					{
						return true;
					}
				}
				return fail( next,
				    "expected an instruction immediately after .loc_intermediate" );
			}

			bool debug_numbers( unsigned count )
			{
				for ( unsigned index = 0; index < count; ++index )
				{
					std::uint64_t value{};
					if ( !unsigned_literal( value ) )
					{
						return false;
					}
				}
				return true;
			}

			bool debug_value()
			{
				for ( ;; )
				{
					if ( current_.kind != token_kind::integer
					    && current_.kind != token_kind::identifier
					    && current_.kind != token_kind::string )
					{
						return fail(
						    current_.span, "expected a debug data value" );
					}
					if ( !advance() )
					{
						return false;
					}
					if ( current_.kind != token_kind::plus
					    && current_.kind != token_kind::minus )
					{
						return true;
					}
					if ( !advance() )
					{
						return false;
					}
				}
			}

			bool parse_file()
			{
				std::uint64_t index{};
				if ( !advance() || !unsigned_literal( index ) )
				{
					return false;
				}
				debug_files_.insert_or_assign( index, std::nullopt );
				if ( current_.kind != token_kind::string )
				{
					return fail( current_.span, "expected a string literal" );
				}
				if ( !advance() )
				{
					return false;
				}
				if ( current_.kind != token_kind::comma )
				{
					return true;
				}
				return advance() && debug_numbers( 1 ) && comma()
				    && debug_numbers( 1 );
			}

			bool parse_intermediate_section()
			{
				if ( !module_->intermediate_source_section )
				{
					module_->intermediate_source_section = current_.span;
				}
				if ( !advance() || !expect( token_kind::left_brace, "'{'" ) )
				{
					return false;
				}
				do
				{
					if ( !expect( ".code_block" )
					    || !expect( token_kind::left_brace, "'{'" )
					    || !expect( ".ir_name" )
					    || !expect( token_kind::colon, "':'" ) )
					{
						return false;
					}
					if ( current_.text != "\"TileIR\"" )
					{
						return fail( current_.span,
						    "expected \"TileIR\" intermediate language" );
					}
					if ( !advance() || !expect( ".sourceFileName" )
					    || !expect( token_kind::colon, "':'" ) )
					{
						return false;
					}
					const auto file = current_.span;
					std::uint64_t index{};
					if ( !unsigned_literal( index ) )
					{
						return false;
					}
					const auto found = debug_files_.find( index );
					if ( found == debug_files_.end() || found->second )
					{
						return fail( file,
						    ".sourceFileName requires a preceding .file" );
					}
					if ( current_.text != ".source_begin" )
					{
						return fail(
						    current_.span, "expected .source_begin" );
					}
					input_.skip_intermediate_source( current_.span );
					if ( !advance()
					    || !expect( token_kind::right_brace, "'}'" ) )
					{
						return false;
					}
				} while ( current_.text == ".code_block" );
				return expect( token_kind::right_brace, "'}'" );
			}

			bool parse_section()
			{
				if ( !advance() )
				{
					return false;
				}
				if ( current_.kind != token_kind::identifier
				    || !current_.text.starts_with( ".debug_" ) )
				{
					return fail( current_.span, "unsupported section" );
				}
				if ( !advance() || !expect( token_kind::left_brace, "'{'" ) )
				{
					return false;
				}
				while ( current_.kind != token_kind::right_brace )
				{
					if ( current_.kind == token_kind::identifier
					    && !current_.text.starts_with( '.' ) )
					{
						if ( !advance()
						    || !expect( token_kind::colon, "':'" ) )
						{
							return false;
						}
						continue;
					}
					if ( current_.kind != token_kind::identifier
					    || ( current_.text != ".b8" && current_.text != ".b16"
					        && current_.text != ".b32"
					        && current_.text != ".b64" ) )
					{
						return fail( current_.span,
						    "expected a .b8, .b16, .b32, or .b64 data "
						    "directive" );
					}
					if ( !advance() || !debug_value() )
					{
						return false;
					}
					while ( current_.kind == token_kind::comma )
					{
						if ( !advance() || !debug_value() )
						{
							return false;
						}
					}
				}
				return advance();
			}

			lexer& input_;
			token current_{};
			std::optional<diagnostic> failure_;
			module* module_{};
			entry* entry_{};
			std::uint32_t depth_{};
			std::unordered_map<std::string, symbol, transparent_string_hash,
			    std::equal_to<>>
			    symbols_;
			std::vector<shadowed_symbol> shadowed_;
			std::vector<std::size_t> scopes_;
			std::unordered_map<std::string, module_symbol, transparent_string_hash,
			    std::equal_to<>>
			    globals_;
			std::vector<register_declaration> legacy_registers_;
			std::vector<variable_declaration> legacy_locals_;
			bool has_function_{};
			bool has_variadic_{};
			std::vector<pending_label> labels_;
			std::vector<pending_directive> directives_;
			std::vector<pending_branch_target> pending_targets_;
			// A declared .file has no pending span; otherwise retain its first reference.
			std::unordered_map<std::uint64_t, std::optional<source_span>> debug_files_;
			std::size_t previous_end_{};
			// Array extents of the declarator variable_name parsed last.
			std::vector<std::uint64_t> extents_;
			bool module_nounroll_{};
			bool entry_nounroll_{};
			struct
			{
				bool nounroll{};
				bool frequency{};
			} block_pragmas_;
			// The `mask()` address whose bytes an initializer is spelling.
			std::optional<initializer_address> pending_mask_;
			element_use element_operands_{};
		};
	}

	const variable_declaration& symbol_declaration(
	    const module& input, const entry& scope, symbol_id symbol ) noexcept
	{
		return symbol.index < scope.module_variables
		    ? input.variables[ symbol.index ]
		    : scope.variables[ symbol.index - scope.module_variables ];
	}

	std::uint64_t variable_bytes( const variable_declaration& value ) noexcept
	{
		return std::uint64_t{ value.type.bits / 8u }
		* std::max<std::uint64_t>( value.count, 1 );
	}

	std::uint32_t round_to_single( std::uint64_t bits )
	{
		const auto sign = static_cast<std::uint32_t>( bits >> 32 ) & 0x80000000u;
		const auto exponent = static_cast<int>( ( bits >> 52 ) & 0x7ff );
		const auto fraction = bits & ( ( std::uint64_t{ 1 } << 52 ) - 1 );
		if ( exponent == 0x7ff )
		{
			return sign | 0x7f800000u
			    | ( fraction == 0
			            ? 0u
			            : 0x00400000u | static_cast<std::uint32_t>( fraction >> 29 ) );
		}
		const int biased = ( exponent == 0 ? 1 : exponent ) - 1023 + 127;
		if ( biased >= 0xff )
		{
			return sign | 0x7f800000u;
		}
		const int shift = biased >= 1 ? 29 : 29 + 1 - biased;
		if ( shift >= 54 )
		{
			return sign;
		}
		const auto significand
		    = exponent == 0 ? fraction : fraction | ( std::uint64_t{ 1 } << 52 );
		auto kept = significand >> shift;
		const auto remainder = significand & ( ( std::uint64_t{ 1 } << shift ) - 1 );
		const auto half = std::uint64_t{ 1 } << ( shift - 1 );
		if ( remainder > half || ( remainder == half && ( kept & 1 ) != 0 ) )
		{
			++kept;
		}
		const auto magnitude = biased >= 1
		    ? ( static_cast<std::uint32_t>( biased - 1 ) << 23 )
		        + static_cast<std::uint32_t>( kept )
		    : static_cast<std::uint32_t>( kept );
		return sign | magnitude;
	}
	std::expected<module, diagnostic> parse_module( std::string_view text )
	{
		lexer input( text );
		auto header = parse_module_header( input );
		if ( !header )
		{
			return std::unexpected( std::move( header.error() ) );
		}
		ptx::module result{};
		result.header = std::move( *header );
		input.begin_module_body();
		module_parser parser( input );
		if ( !parser.parse( result ) )
		{
			return std::unexpected( parser.take_error() );
		}
		return result;
	}
}
