#include <kerneldec/cuda/emit.hh>

#include "render/nodes.hh"
#include "structure/control_flow.hh"
#include "structure/indices.hh"
#include "structure/parameters.hh"
#include "structure/records.hh"

#include <algorithm>
#include <array>
#include <charconv>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

namespace kerneldec::cuda
{
	namespace render
	{
		std::string decimal( std::uint64_t value )
		{
			std::array<char, 20> buffer{};
			const auto result
			    = std::to_chars( buffer.data(), buffer.data() + buffer.size(), value );
			return { buffer.data(), result.ptr };
		}

		std::string_view type_name( ir::width type )
		{
			switch ( type )
			{
			case ir::width::b1:
				return "bool";
			case ir::width::b8:
				return "std::uint8_t";
			case ir::width::b16:
				return "std::uint16_t";
			case ir::width::b32:
				return "std::uint32_t";
			case ir::width::b64:
				return "std::uint64_t";
			case ir::width::b128:
				return "ulonglong2";
			}
			std::unreachable();
		}

		bool small_integer( ir::width type )
		{
			return type == ir::width::b8 || type == ir::width::b16;
		}

		ir::width computation_width( ir::width type )
		{
			return type == ir::width::b64 ? ir::width::b64 : ir::width::b32;
		}

		void write_cstddef_include( ir::width, std::string_view, std::string& output )
		{
			output += "\n#include <cstddef>\n";
		}

		void helper_registry::require( helper_writer writer, ir::width type )
		{
			auto found = std::ranges::find( entries_, writer, &entry::writer );
			if ( found == entries_.end() )
			{
				found = entries_.insert( entries_.end(), entry{ writer, {} } );
			}
			found->widths[ static_cast<std::size_t>( type ) ] = true;
		}

		void helper_registry::write( std::string_view prefix, std::string& output ) const
		{
			for ( const auto& requested : entries_ )
			{
				for ( const auto type : { ir::width::b1, ir::width::b8,
				          ir::width::b16, ir::width::b32, ir::width::b64 } )
				{
					if ( requested.widths[ static_cast<std::size_t>( type ) ] )
					{
						requested.writer( type, prefix, output );
					}
				}
			}
		}

		namespace
		{
			// CUDA pointers carry generic addresses. Only 64-bit generic/global
			// `.ptr` values round-trip through void*. Keep address-taken parameters
			// in their original storage type.
			std::vector<bool> pointer_parameters( const ir::kernel& kernel )
			{
				std::vector<bool> result( kernel.parameters.size() );
				for ( std::size_t index = 0; index < result.size(); ++index )
				{
					const auto& parameter = kernel.parameters[ index ];
					const auto space = parameter.pointer_space;
					result[ index ] = parameter.type == ir::width::b64
					    && !parameter.aggregate() && !parameter.grid_constant
					    && space
					    && ( *space == ir::address_space::generic
					        || *space == ir::address_space::global );
				}
				if ( std::ranges::none_of(
				         result, []( bool pointer ) { return pointer; } ) )
				{
					return result;
				}
				for ( const auto& expression : kernel.expressions )
				{
					const auto* address = std::get_if<ir::parameter_address>(
					    &expression.operation );
					if ( address && address->parameter.index < result.size() )
					{
						result[ address->parameter.index ] = false;
					}
				}
				return result;
			}
		}

		context::context( const ir::kernel& kernel, std::string_view prefix,
		    std::string& output, helper_registry& helpers, symbol_table symbols,
		    std::span<const std::string> parameter_types, bool readable_parameters )
		    : kernel_( kernel )
		    , prefix_( prefix )
		    , output_( &output )
		    , helpers_( helpers )
		    , symbols_( symbols )
		    , parameter_types_( parameter_types )
		    , readable_parameters_( readable_parameters )
		{
			if ( readable_parameters_ && parameter_types_.empty() )
			{
				pointer_parameters_ = pointer_parameters( kernel );
			}
		}

		void context::parameter_name( std::size_t index )
		{
			name( parameter_types_.empty() ? 'p' : 'a', index );
		}

		bool context::floating_parameter( std::uint32_t index ) const
		{
			if ( index >= kernel_.parameters.size() )
			{
				return false;
			}
			const auto& parameter = kernel_.parameters[ index ];
			if ( !parameter_types_.empty() )
			{
				// A demangled C++ signature always wins over the `.param` spelling.
				if ( index >= parameter_types_.size() )
				{
					return false;
				}
				const auto& type = parameter_types_[ index ];
				return ( type == "float" && parameter.type == ir::width::b32 )
				    || ( type == "double" && parameter.type == ir::width::b64 );
			}
			return readable_parameters_ && parameter.floating
			    && ( parameter.type == ir::width::b32
			        || parameter.type == ir::width::b64 );
		}

		bool context::pointer_parameter( std::uint32_t index ) const
		{
			return index < pointer_parameters_.size() && pointer_parameters_[ index ];
		}

		void context::parameter_bits( std::uint32_t index )
		{
			if ( !readable_parameters_ || !floating_parameter( index ) )
			{
				if ( pointer_parameter( index ) )
				{
					*output_ += "reinterpret_cast<std::uint64_t>(";
					name( 'p', index );
					*output_ += ')';
					return;
				}
				name( 'p', index );
				return;
			}
			const bool wide = kernel_.parameters[ index ].type == ir::width::b64;
			*output_ += wide ? "static_cast<std::uint64_t>(__double_as_longlong("
			                 : "__float_as_uint(";
			parameter_name( index );
			*output_ += wide ? "))" : ")";
		}

		std::string& context::output()
		{
			return *output_;
		}

		void context::set_output( std::string& output )
		{
			output_ = &output;
		}

		void context::set_readable( readable_view view )
		{
			readable_ = view;
		}

		void context::set_statement( std::optional<std::size_t> statement )
		{
			statement_ = statement;
		}

		const ir::kernel& context::kernel() const
		{
			return kernel_;
		}

		const ir::expression& context::at( ir::expression_id id ) const
		{
			return kernel_.expressions[ id.index ];
		}

		std::string_view context::prefix() const
		{
			return prefix_;
		}

		const ir::memory_variable& context::memory_variable( std::uint32_t index ) const
		{
			const auto module_count = symbols_.module_variables.size();
			return index < module_count
			    ? symbols_.module_variables[ index ]
			    : kernel_.memory_variables[ index - module_count ];
		}

		void context::require_helper( helper_writer writer, ir::width type )
		{
			if ( !readable_.measuring )
			{
				helpers_.require( writer, type );
			}
		}

		void context::name( char category, std::size_t index )
		{
			if ( category == 'r' && statement_ )
			{
				for ( const auto& write : readable_.renamed )
				{
					if ( write.statement == *statement_ && write.from == index )
					{
						index = write.to;
						break;
					}
				}
			}
			if ( category == 'r' && index < readable_.names.size()
			    && !readable_.names[ index ].empty() )
			{
				*output_ += readable_.names[ index ];
				return;
			}
			if ( category == 'f' && index < symbols_.function_names.size()
			    && !symbols_.functions[ index ].external_abi )
			{
				*output_ += symbols_.function_names[ index ];
				return;
			}
			if ( category == 'k' && index < symbols_.kernel_names.size() )
			{
				*output_ += symbols_.kernel_names[ index ];
				return;
			}
			*output_ += prefix_;
			*output_ += category;
			*output_ += decimal( index );
		}

		void context::function_symbol( std::size_t index )
		{
			if ( index < symbols_.function_names.size() )
			{
				*output_ += symbols_.function_names[ index ];
				return;
			}
			name( 'f', index );
		}

		void context::variable_name( std::uint32_t index )
		{
			const auto module_count = symbols_.module_variables.size();
			if ( index < module_count )
			{
				*output_ += symbols_.module_names[ index ];
			}
			else
			{
				name( 's', symbols_.local_base + index - module_count );
			}
		}

		std::optional<ir::expression_id> context::replaced( ir::expression_id id ) const
		{
			const auto* read = std::get_if<ir::variable_read>( &at( id ).operation );
			if ( !read )
			{
				return std::nullopt;
			}
			if ( id.index < readable_.at_read.size() && readable_.at_read[ id.index ] )
			{
				return readable_.at_read[ id.index ];
			}
			const auto variable = read->variable.index;
			return variable < readable_.at_variable.size()
			    ? readable_.at_variable[ variable ]
			    : std::nullopt;
		}

		std::optional<ir::expression_id> context::replacement(
		    std::uint32_t variable ) const
		{
			if ( statement_ )
			{
				for ( const auto& site : readable_.at_statement )
				{
					if ( site.statement == *statement_
					    && site.variable == variable )
					{
						return site.value;
					}
				}
			}
			return variable < readable_.at_variable.size()
			    ? readable_.at_variable[ variable ]
			    : std::nullopt;
		}

		namespace
		{
			// Equal width alone does not guarantee the exact C++ type.
			bool exactly_typed(
			    const ir::kernel& kernel, const ir::expression& value, bool readable )
			{
				const auto type = value.type;
				const auto constant_amount = [ & ]( ir::expression_id amount )
				{
					return std::holds_alternative<ir::constant>(
					    kernel.expressions[ amount.index ].operation );
				};
				return std::visit(
				    [ & ]<typename Node>( const Node& operation )
				    {
					    if constexpr ( std::is_same_v<Node, ir::variable_read>
					        || std::is_same_v<Node, ir::parameter_read>
					        || std::is_same_v<Node, ir::constant>
					        || std::is_same_v<Node, ir::builtin_read>
					        || std::is_same_v<Node, ir::zero_extend>
					        || std::is_same_v<Node, ir::sign_extend>
					        || std::is_same_v<Node, ir::truncate>
					        || std::is_same_v<Node, ir::float_to_integer>
					        || std::is_same_v<Node, ir::integer_to_float>
					        || std::is_same_v<Node, ir::float_convert>
					        || std::is_same_v<Node, ir::float_round_integral>
					        || std::is_same_v<Node, ir::float_flush_subnormal>
					        || std::is_same_v<Node, ir::float_canonicalize_nan>
					        || std::is_same_v<Node, ir::float_clamp_unit>
					        || std::is_same_v<Node, ir::float_relu>
					        || std::is_same_v<Node, ir::float_saturate_finite>
					        || std::is_same_v<Node, ir::narrow_unpack>
					        || std::is_same_v<Node, ir::tf32_convert>
					        || std::is_same_v<Node, ir::compare>
					        || std::is_same_v<Node, ir::select> )
					    {
						    return true;
					    }
					    else if constexpr ( std::is_same_v<Node,
					                            ir::parameter_load>
					        || std::is_same_v<Node, ir::float_compare>
					        || std::is_same_v<Node, ir::float_binary>
					        || std::is_same_v<Node, ir::float_unary>
					        || std::is_same_v<Node,
					            ir::float_fused_multiply_add>
					        || std::is_same_v<Node, ir::float_approximate>
					        || std::is_same_v<Node,
					            ir::float_approximate_divide>
					        || std::is_same_v<Node, ir::float_extremum> )
					    {
						    return readable;
					    }
					    else if constexpr ( std::is_same_v<Node, ir::add>
					        || std::is_same_v<Node, ir::subtract>
					        || std::is_same_v<Node, ir::multiply>
					        || std::is_same_v<Node, ir::bitwise_and>
					        || std::is_same_v<Node, ir::bitwise_or>
					        || std::is_same_v<Node, ir::bitwise_xor>
					        || std::is_same_v<Node, ir::bitwise_not> )
					    {
						    return type != ir::width::b128;
					    }
					    else if constexpr ( std::is_same_v<Node, ir::shift_left>
					        || std::is_same_v<Node, ir::shift_right_logical> )
					    {
						    return type != ir::width::b64
						        || constant_amount( operation.amount );
					    }
					    else if constexpr ( std::is_same_v<Node,
					                            ir::function_address>
					        || std::is_same_v<Node, ir::symbol_address>
					        || std::is_same_v<Node, ir::generic_to_space>
					        || std::is_same_v<Node, ir::space_to_generic> )
					    {
						    return type == ir::width::b64;
					    }
					    else if constexpr ( std::is_same_v<Node, ir::load> )
					    {
						    return operation.access
						        == ir::memory_access::weak
						        && !operation.hints.any();
					    }
					    else
					    {
						    return false;
					    }
				    },
				    value.operation );
			}
		}

		void context::substitute( ir::expression_id value, ir::width type, bool delimited )
		{
			if ( !readable_.at_read.empty() )
			{
				const structure::unsigned_expressions expressions{
				    kernel_, readable_.at_read, readable_.at_variable };
				const auto reduced = expressions.simplify( value );
				if ( reduced.literal )
				{
					emit( *this, ir::constant{ *reduced.literal }, type );
					return;
				}
				value = reduced.source;
			}
			const auto& replacement = at( value );
			if ( !exactly_typed( kernel_, replacement, readable() ) )
			{
				cast( value, type );
				return;
			}
			// A select spells its own parentheses.
			const bool compound = !delimited
			    && std::visit(
			        []<typename Node>( const Node& )
			        {
				        return !atomic_expression<Node>
				            && !std::is_same_v<Node, ir::select>;
			        },
			        replacement.operation );
			if ( compound )
			{
				*output_ += '(';
			}
			expression( value );
			if ( compound )
			{
				*output_ += ')';
			}
		}

		void context::expression( ir::expression_id id )
		{
			const auto& value = at( id );
			if ( const auto replacement = replaced( id ) )
			{
				substitute( *replacement, value.type );
				return;
			}
			if ( const auto* read = std::get_if<ir::variable_read>( &value.operation ) )
			{
				register_read( read->variable.index, true );
				return;
			}
			if ( !readable_.at_read.empty() )
			{
				const structure::unsigned_expressions expressions{
				    kernel_, readable_.at_read, readable_.at_variable };
				const auto reduced = expressions.simplify( id );
				if ( reduced.literal )
				{
					emit( *this, ir::constant{ *reduced.literal }, value.type );
					return;
				}
				if ( reduced.source != id )
				{
					substitute( reduced.source, value.type );
					return;
				}
			}
			std::visit( [ & ]( const auto& operation )
			    { emit( *this, operation, value.type ); }, value.operation );
		}

		void context::argument( ir::expression_id id )
		{
			if ( const auto replacement = replaced( id ) )
			{
				substitute( *replacement, at( id ).type, true );
				return;
			}
			expression( id );
		}

		void context::value( ir::expression_id id )
		{
			const auto replacement = replaced( id );
			expression( replacement ? *replacement : id );
		}

		void context::read( std::uint32_t variable )
		{
			if ( const auto replacement = this->replacement( variable ) )
			{
				expression( *replacement );
				return;
			}
			register_read( variable, true );
		}

		std::optional<std::uint64_t> context::literal( ir::expression_id id ) const
		{
			if ( readable_.at_read.empty() )
			{
				const auto* value
				    = std::get_if<ir::constant>( &at( id ).operation );
				return value ? std::optional{ value->value } : std::nullopt;
			}
			return structure::unsigned_expressions{
			    kernel_, readable_.at_read, readable_.at_variable }
			    .literal( id );
		}

		void context::operand( ir::expression_id id )
		{
			const bool compound = std::visit( []<typename Node>( const Node& )
			    { return !atomic_expression<Node>; }, at( id ).operation );
			if ( compound )
			{
				*output_ += '(';
			}
			expression( id );
			if ( compound )
			{
				*output_ += ')';
			}
		}

		void context::binary(
		    ir::expression_id left, std::string_view symbol, ir::expression_id right )
		{
			// In a 64-bit comparison, a `u` literal needs the other operand
			// to force conversion to std::uint64_t, including on LP64.
			const auto type = at( left ).type;
			const auto promoted = [ & ]( ir::expression_id id )
			{
				if ( !readable() || type != at( right ).type || literal( id )
				    || at( id ).type != ir::width::b64 )
				{
					return false;
				}
				return exactly_typed(
				    kernel_, at( replaced( id ).value_or( id ) ), readable() );
			};
			const auto write_operand
			    = [ & ]( ir::expression_id id, ir::expression_id other )
			{
				if ( readable() && type == at( right ).type )
				{
					if ( const auto bits = literal( id ) )
					{
						const bool shortable = type == ir::width::b32
						    || ( type == ir::width::b64
						        && *bits <= 0xffff'ffff
						        && promoted( other ) );
						if ( shortable )
						{
							*output_ += decimal( *bits );
							*output_ += 'u';
							return;
						}
					}
				}
				operand( id );
			};
			write_operand( left, right );
			*output_ += symbol;
			write_operand( right, left );
		}

		void context::begin_cast( ir::width type )
		{
			*output_ += "static_cast<";
			*output_ += type_name( type );
			*output_ += ">(";
		}

		void context::cast( ir::expression_id value, ir::width type )
		{
			if ( !readable_.at_read.empty() && type != at( value ).type
			    && type != ir::width::b1 && type != ir::width::b128 )
			{
				const structure::unsigned_expressions expressions{
				    kernel_, readable_.at_read, readable_.at_variable };
				const auto reduced = expressions.convert( value, type );
				if ( reduced.literal )
				{
					emit( *this, ir::constant{ *reduced.literal }, type );
					return;
				}
				value = reduced.source;
				if ( at( value ).type == type )
				{
					substitute( value, type );
					return;
				}
			}
			const auto source = replaced( value ).value_or( value );
			const bool same_width = at( value ).type == type;
			const bool exact = ( same_width || source != value )
			    && exactly_typed( kernel_, at( source ), readable() );
			if ( same_width && exact )
			{
				operand( value );
				return;
			}
			begin_cast( type );
			// Preserve a folded register's conversion before changing width.
			expression( same_width || exact ? source : value );
			*output_ += ')';
		}

		void context::arithmetic_operand( ir::expression_id value, ir::width type )
		{
			// Narrow operations need wrapping casts; 64-bit promotion depends
			// on the other operand.
			if ( readable() && type == ir::width::b32 && at( value ).type == type )
			{
				if ( const auto bits = literal( value ) )
				{
					*output_ += decimal( *bits );
					*output_ += 'u';
					return;
				}
			}
			if ( small_integer( type ) )
			{
				cast( value, ir::width::b32 );
			}
			else
			{
				operand( value );
			}
		}

		void context::integer_binary( ir::expression_id left, std::string_view symbol,
		    ir::expression_id right, ir::width type )
		{
			const bool cast_result = small_integer( type ) || type == ir::width::b1;
			if ( cast_result )
			{
				begin_cast( type );
			}
			if ( type == ir::width::b1 && readable() )
			{
				predicate( *this, left, false, true );
				*output_ += symbol;
				predicate( *this, right, false, true );
			}
			else
			{
				// A std::uint64_t operand promotes a `u` literal to the exact
				// result type even on LP64.
				const auto promoted = [ & ]( ir::expression_id id )
				{
					if ( !readable() || type != ir::width::b64 || literal( id )
					    || at( id ).type != ir::width::b64 )
					{
						return false;
					}
					return exactly_typed( kernel_,
					    at( replaced( id ).value_or( id ) ), readable() );
				};
				const auto write_operand
				    = [ & ]( ir::expression_id id, ir::expression_id other )
				{
					if ( type == ir::width::b64 )
					{
						if ( const auto bits = literal( id ); bits
						    && *bits <= 0xffff'ffff && promoted( other ) )
						{
							*output_ += decimal( *bits );
							*output_ += 'u';
							return;
						}
					}
					arithmetic_operand( id, type );
				};
				write_operand( left, right );
				*output_ += symbol;
				write_operand( right, left );
			}
			if ( cast_result )
			{
				*output_ += ')';
			}
		}
	}

	namespace
	{
		bool valid_entry_name( std::string_view name )
		{
			constexpr std::string_view letters
			    = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
			constexpr std::string_view identifier
			    = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_";
			if ( name.empty() || letters.find( name.front() ) == std::string_view::npos
			    || name.find_first_not_of( identifier ) != std::string_view::npos
			    || name.contains( "__" ) )
			{
				return false;
			}

			constexpr std::string_view reserved[] = { "alignas", "alignof", "and",
			    "and_eq", "asm", "auto", "bitand", "bitor", "bool", "break", "case",
			    "catch", "char", "char16_t", "char32_t", "class", "compl", "const",
			    "constexpr", "const_cast", "continue", "decltype", "default", "delete",
			    "do", "double", "dynamic_cast", "else", "enum", "explicit", "export",
			    "extern", "false", "float", "for", "friend", "goto", "if", "inline",
			    "int", "long", "mutable", "namespace", "new", "noexcept", "not",
			    "not_eq", "nullptr", "operator", "or", "or_eq", "private", "protected",
			    "public", "register", "reinterpret_cast", "return", "short", "signed",
			    "sizeof", "static", "static_assert", "static_cast", "struct", "switch",
			    "template", "this", "thread_local", "throw", "true", "try", "typedef",
			    "typeid", "typename", "union", "unsigned", "using", "virtual", "void",
			    "volatile", "wchar_t", "while", "xor", "xor_eq", "std", "threadIdx",
			    "blockIdx", "blockDim", "gridDim", "warpSize", "dim3", "size_t",
			    "ptrdiff_t", "intptr_t", "uintptr_t", "intmax_t", "uintmax_t",
			    "INTMAX_MIN", "INTMAX_MAX", "UINTMAX_MAX", "INTPTR_MIN", "INTPTR_MAX",
			    "UINTPTR_MAX", "PTRDIFF_MIN", "PTRDIFF_MAX", "SIZE_MAX",
			    "SIG_ATOMIC_MIN", "SIG_ATOMIC_MAX", "WCHAR_MIN", "WCHAR_MAX",
			    "WINT_MIN", "WINT_MAX", "INTMAX_C", "UINTMAX_C" };
			if ( std::ranges::find( reserved, name ) != std::ranges::end( reserved ) )
			{
				return false;
			}

			for ( const std::string_view prefix :
			    { "int", "uint", "int_least", "uint_least", "int_fast", "uint_fast" } )
			{
				if ( !name.starts_with( prefix ) )
				{
					continue;
				}
				const auto tail = name.substr( prefix.size() );
				for ( const std::string_view bits : { "8", "16", "32", "64" } )
				{
					if ( tail.starts_with( bits )
					    && tail.substr( bits.size() ) == "_t" )
					{
						return false;
					}
				}
			}
			for ( const std::string_view prefix :
			    { "INT", "UINT", "INT_LEAST", "UINT_LEAST", "INT_FAST", "UINT_FAST" } )
			{
				if ( !name.starts_with( prefix ) )
				{
					continue;
				}
				const auto tail = name.substr( prefix.size() );
				for ( const std::string_view bits : { "8", "16", "32", "64" } )
				{
					if ( tail.starts_with( bits ) )
					{
						for ( const auto suffix : { "_MIN", "_MAX", "_C" } )
						{
							if ( tail.substr( bits.size() ) == suffix )
							{
								return false;
							}
						}
					}
				}
			}
			for ( const auto type : { "char", "uchar", "short", "ushort", "int", "uint",
			          "long", "ulong", "longlong", "ulonglong", "float", "double" } )
			{
				if ( name.starts_with( type )
				    && name.size() == std::string_view( type ).size() + 1
				    && std::string_view( "1234" ).find( name.back() )
				        != std::string_view::npos )
				{
					return false;
				}
			}
			return true;
		}

		[[nodiscard]] std::vector<ir::width> result_types( const ir::kernel& function )
		{
			std::vector<ir::width> result;
			result.reserve( function.results.size() );
			for ( const auto value : function.results )
			{
				result.push_back( function.variables[ value.index ] );
			}
			return result;
		}

		void emit_statement( render::context& renderer, const ir::assign& operation )
		{
			renderer.name( 'r', operation.destination.index );
			renderer.output() += " = ";
			renderer.assigned_value( operation );
		}

		void emit_statement( render::context& renderer, const ir::barrier& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::warp_barrier& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::memory_fence& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::trap& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::sleep& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::warp_shuffle& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::warp_vote& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::active_mask& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::warp_reduce& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::barrier_arrive& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::barrier_reduce& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::warp_elect& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::grid_dependency& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::warp_match& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::special_fence& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::performance_event& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::register_limit& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::mbarrier_layout_check& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::assign_pair& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::texture_fetch& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::surface_load& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::surface_store& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::surface_reduce& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::vector_load& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::vector_store& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::assign_elements& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::store& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::assign_with_carry& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::atomic_update& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::atomic_compare_exchange& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::atomic_vector_update& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::branch& operation )
		{
			renderer.output() += "goto ";
			renderer.name( 'l', operation.target.index );
		}

		void emit_statement( render::context& renderer, const ir::label& operation )
		{
			renderer.name( 'l', operation.id.index );
			renderer.output() += ':';
		}

		void emit_statement( render::context& renderer, const ir::return_statement& )
		{
			auto& output = renderer.output();
			const auto& kernel = renderer.kernel();
			output += "return";
			if ( kernel.results.empty() )
			{
				return;
			}
			output += ' ';
			if ( kernel.results.size() == 1 )
			{
				renderer.read( kernel.results.front().index );
				return;
			}
			render::result_type( output, renderer.prefix(), result_types( kernel ) );
			output += '{';
			bool first = true;
			for ( const auto result : kernel.results )
			{
				output += first ? " " : ", ";
				first = false;
				renderer.read( result.index );
			}
			output += " }";
		}

		void emit_statement( render::context& renderer, const ir::call& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::cluster_barrier& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::cluster_fence& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::cluster_load& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::cluster_store& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::cluster_atomic& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::cluster_async_store& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::cluster_async_reduce& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::multimem_access& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::multimem_bulk& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::fabric_transfer& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::fabric_submit& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::fabric_wait& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::hardware_approximation& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::mixed_arithmetic& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::stack_save& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::stack_restore& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::stack_allocate_aligned& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::legacy_shuffle& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::legacy_vote& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::discard_cache& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::bulk_apply_priority& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::tensor_apply_priority& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::trace_mark& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::sparse_compress& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::sparse_decompress& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::convert_instruction& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::launch_cancel_request& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::launch_cancel_query& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::indirect_call& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::indexed_branch& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::prefetch& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::apply_priority& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::tensor_instruction& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::warpgroup_statement& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::tcgen05_instruction& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::create_policy& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::async_copy& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::async_copy_commit& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::async_copy_wait& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::async_copy_arrive& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::mbarrier_init& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::mbarrier_invalidate& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::mbarrier_arrive& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::mbarrier_transaction& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::bulk_copy& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::bulk_reduce& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::bulk_prefetch& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::bulk_commit& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::bulk_wait& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::proxy_fence& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::tensor_copy& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::tensor_reduce& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::tensor_prefetch& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::tensormap_fence& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement( render::context& renderer, const ir::bulk_store& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::tensormap_copy& operation )
		{
			render::emit( renderer, operation );
		}

		void emit_statement(
		    render::context& renderer, const ir::tensormap_replace& operation )
		{
			render::emit( renderer, operation );
		}

		void declare_space( const ir::memory_variable& variable, std::string& output )
		{
			switch ( variable.space )
			{
			case ir::address_space::shared:
				output += variable.external ? "extern __shared__ " : "__shared__ ";
				break;
			case ir::address_space::constant:
				output
				    += variable.external ? "extern __constant__ " : "__constant__ ";
				break;
			case ir::address_space::global:
			case ir::address_space::generic:
			case ir::address_space::param:
				output += variable.external ? "extern __device__ " : "__device__ ";
				if ( variable.managed )
				{
					output += "__managed__ ";
				}
				break;
			case ir::address_space::local:
				break;
			}
		}

		void initializer_bytes( std::span<const std::uint8_t> bytes, std::string& output )
		{
			for ( std::size_t index = 0; index < bytes.size(); ++index )
			{
				output += index == 0 ? " " : ", ";
				output += render::decimal( bytes[ index ] );
			}
		}

		void declare_memory( const ir::memory_variable& variable, std::string_view name,
		    std::string& output )
		{
			// CUDA C++ has no spelling for a UUID global. Keep its sole PTX definition
			// in a non-inlined address getter shared by all references.
			if ( variable.unified )
			{
				const auto& [ high, low ] = *variable.unified;
				output += "static __device__ __noinline__ std::uint64_t ";
				output += name;
				output += "()\n{\n    std::uint64_t address;\n"
				          "    asm(\"{ .global .attribute(.unified(";
				output += render::decimal( high );
				output += ',';
				output += render::decimal( low );
				output += ")) .align ";
				output += render::decimal( variable.alignment );
				output += " .b8 ";
				output += name;
				output += "_data";
			}
			else
			{
				declare_space( variable, output );
				output += "alignas(";
				output += render::decimal( variable.alignment );
				output += ") std::uint8_t ";
				output += name;
			}
			output += '[';
			if ( !variable.external || variable.size_bytes != 0 )
			{
				output += render::decimal( variable.size_bytes );
			}
			output += ']';
			if ( !variable.initializer.empty() )
			{
				output += " = {";
				initializer_bytes( variable.initializer, output );
				output += " }";
			}
			else if ( variable.space == ir::address_space::local )
			{
				output += "{}";
			}
			if ( variable.unified )
			{
				output += "; mov.u64 %0, ";
				output += name;
				output
				    += "_data; }\" : \"=l\"(address));\n    return address;\n}\n";
			}
			else
			{
				output += ";\n";
			}
		}

		// Packed pointer members let NVCC relocate addresses without inserting
		// padding into the PTX byte layout.
		void declare_address_initialized( const ir::memory_variable& variable,
		    std::string_view name, const std::string& type,
		    std::span<const std::string> variable_names,
		    std::span<const std::string> function_names,
		    std::span<const std::string> kernel_names, std::string& output )
		{
			output += "#pragma pack(push, 1)\nstruct ";
			output += type;
			output += "\n{\n";
			std::string values;
			std::uint32_t position = 0;
			const auto byte_run = [ & ]( std::uint32_t end )
			{
				if ( end == position )
				{
					return;
				}
				output += "    std::uint8_t b";
				output += render::decimal( position );
				output += '[';
				output += render::decimal( end - position );
				output += "];\n";
				values += values.empty() ? " {" : ", {";
				const auto available
				    = std::min<std::size_t>( variable.initializer.size(), end );
				if ( position < available )
				{
					initializer_bytes(
					    std::span( variable.initializer )
					        .subspan( position, available - position ),
					    values );
					values += ' ';
				}
				values += '}';
				position = end;
			};
			for ( const auto& address : variable.addresses )
			{
				byte_run( address.offset );
				output += "    const void* a";
				output += render::decimal( address.offset );
				output += ";\n";
				values += values.empty() ? " " : ", ";
				if ( address.function || address.kernel )
				{
					values += "reinterpret_cast<const void*>(&";
					values += address.kernel ? kernel_names[ address.target ]
					                         : function_names[ address.target ];
					values += ')';
				}
				else
				{
					values += "reinterpret_cast<const std::uint8_t*>(";
					values += variable_names[ address.target ];
					values += ')';
					if ( address.addend != 0 )
					{
						values += " + ";
						values += render::decimal( address.addend );
					}
				}
				position = address.offset + 8;
			}
			byte_run( variable.size_bytes );
			output += "};\n#pragma pack(pop)\n";
			declare_space( variable, output );
			output += "alignas(";
			output += render::decimal( variable.alignment );
			output += ") ";
			output += type;
			output += ' ';
			output += name;
			output += "[1] = { {";
			output += values;
			output += " } };\n";
		}

		[[nodiscard]] bool function_scope( const ir::memory_variable& variable )
		{
			return variable.space == ir::address_space::shared
			    || variable.space == ir::address_space::local;
		}

		bool has_link_symbol( const ir::kernel& function )
		{
			return function.external
			    || ( function.exported && valid_entry_name( function.name ) );
		}

		// Device functions and adapters use the flattened internal calling convention.
		void emit_signature( const ir::kernel& function, std::string_view prefix,
		    std::size_t index, std::string& output, std::span<const ir::width> results,
		    std::string_view target = {} )
		{
			const bool indirect = !target.empty();
			const bool linked = has_link_symbol( function );
			if ( indirect || ( linked && function.external_abi ) )
			{
				output += "static __device__ ";
			}
			else
			{
				output += linked ? "extern \"C\" __device__ " : "__device__ ";
			}
			render::result_type( output, prefix, results );
			output += ' ';
			if ( linked && !function.external_abi )
			{
				output += function.name;
			}
			else
			{
				output += prefix;
				output += 'f';
				output += render::decimal( index );
			}
			output += '(';
			if ( indirect )
			{
				output += "decltype(&";
				output += target;
				output += ") ";
				output += prefix;
				output += "target";
			}
			for ( std::size_t parameter = 0; parameter < function.parameters.size();
			    ++parameter )
			{
				if ( indirect || parameter != 0 )
				{
					output += ", ";
				}
				output
				    += render::type_name( function.parameters[ parameter ].type );
				output += ' ';
				output += prefix;
				output += 'p';
				output += render::decimal( parameter );
			}
			output += ')';
		}

		std::optional<std::string> source_name( std::string_view name,
		    std::string_view prefix, const std::set<std::string_view>& taken )
		{
			if ( name.starts_with( '%' ) )
			{
				name.remove_prefix( 1 );
			}
			// Vector register lanes are named `v.x` (ISA 6.4.3).
			std::string spelled( name );
			std::ranges::replace( spelled, '.', '_' );
			constexpr std::string_view macros[]
			    = { "assert", "errno", "offsetof", "isnan", "isinf", "isfinite",
			        "isnormal", "signbit", "fpclassify", "setjmp", "va_arg", "va_copy",
			        "va_end", "va_start", "stdin", "stdout", "stderr", "min", "max" };
			if ( !valid_entry_name( spelled ) || spelled.starts_with( prefix )
			    || spelled.find_first_of( "abcdefghijklmnopqrstuvwxyz" )
			        == std::string::npos
			    || std::ranges::contains( macros, spelled )
			    || taken.contains( spelled ) )
			{
				return std::nullopt;
			}
			return spelled;
		}

		bool autogenerated_register( std::string_view name )
		{
			if ( name.starts_with( '%' ) )
			{
				name.remove_prefix( 1 );
			}
			if ( !name.starts_with( 'r' ) )
			{
				return false;
			}
			name.remove_prefix( 1 );
			if ( name.starts_with( 'd' ) )
			{
				name.remove_prefix( 1 );
			}
			return !name.empty()
			    && std::ranges::all_of(
			        name, []( char digit ) { return digit >= '0' && digit <= '9'; } );
		}

		// Line wrapping can restore folded writes. Non-scalar destinations
		// and implicit operands still require integer lvalues.
		std::vector<render::local_kind> floating_locals(
		    const ir::kernel& kernel, const structure::fold_plan& plan )
		{
			using render::local_kind;
			std::vector<local_kind> locals( kernel.variables.size() );
			const auto floating_parameter_read
			    = [ &kernel ]( const ir::expression& value )
			{
				const auto* read
				    = std::get_if<ir::parameter_read>( &value.operation );
				if ( !read || read->parameter.index >= kernel.parameters.size() )
				{
					return false;
				}
				const auto& parameter = kernel.parameters[ read->parameter.index ];
				return parameter.floating && !parameter.aggregate()
				    && parameter.type == value.type;
			};
			// A later bitwise write can rule out float storage for earlier selects.
			// Collect all integer constraints before propagating float types.
			for ( const auto& redirect : plan.redirects )
			{
				locals[ redirect.to ] = local_kind::fixed_bits;
			}
			for ( std::size_t index = 0; index < kernel.statements.size(); ++index )
			{
				const auto& statement = kernel.statements[ index ];
				const auto* assign
				    = std::get_if<ir::assign>( &statement.operation );
				if ( !assign )
				{
					for ( const auto variable : plan.effects[ index ].writes )
					{
						locals[ variable ] = local_kind::fixed_bits;
					}
					for ( const auto variable : plan.effects[ index ].reads )
					{
						locals[ variable ] = local_kind::fixed_bits;
					}
					continue;
				}
				const auto destination = assign->destination.index;
				const auto& value = kernel.expressions[ assign->value.index ];
				if ( value.type != kernel.variables[ destination ] )
				{
					locals[ destination ] = local_kind::fixed_bits;
					continue;
				}
				// Constants preserve their bits in either representation.
				if ( std::holds_alternative<ir::constant>( value.operation ) )
				{
					continue;
				}
				if ( value.type != ir::width::b32 && value.type != ir::width::b64 )
				{
					locals[ destination ] = local_kind::fixed_bits;
					continue;
				}
				const auto& op = value.operation;
				const bool capable = std::holds_alternative<ir::select>( op )
				    || render::native_scalar( value, kernel.expressions, locals )
				    || floating_parameter_read( value )
				    || std::holds_alternative<ir::integer_to_float>( op )
				    || std::holds_alternative<ir::float_convert>( op )
				    || std::holds_alternative<ir::float_round_integral>( op );
				if ( !capable )
				{
					locals[ destination ] = local_kind::fixed_bits;
				}
			}
			// A chain of selects needs at least one native float producer.
			bool changed = true;
			while ( changed )
			{
				changed = false;
				for ( std::size_t index = 0; index < kernel.statements.size();
				    ++index )
				{
					const auto* assign = std::get_if<ir::assign>(
					    &kernel.statements[ index ].operation );
					if ( !assign )
					{
						continue;
					}
					const auto destination = assign->destination.index;
					if ( locals[ destination ] != local_kind::bits )
					{
						continue;
					}
					const auto& value
					    = kernel.expressions[ assign->value.index ];
					const auto& op = value.operation;
					const bool scalar = render::native_scalar(
					                        value, kernel.expressions, locals )
					    || floating_parameter_read( value )
					    || std::holds_alternative<ir::integer_to_float>( op )
					    || std::holds_alternative<ir::float_convert>( op )
					    || std::holds_alternative<ir::float_round_integral>(
					        op );
					if ( scalar )
					{
						locals[ destination ] = local_kind::floating;
						changed = true;
					}
				}
			}
			return locals;
		}

		std::string_view record_field_type( ir::width type, ir::memory_type element )
		{
			switch ( element )
			{
			case ir::memory_type::floating_point:
				if ( type == ir::width::b32 )
				{
					return "float";
				}
				if ( type == ir::width::b64 )
				{
					return "double";
				}
				break;
			case ir::memory_type::signed_integer:
				switch ( type )
				{
				case ir::width::b8:
					return "std::int8_t";
				case ir::width::b16:
					return "std::int16_t";
				case ir::width::b32:
					return "std::int32_t";
				case ir::width::b64:
					return "std::int64_t";
				default:
					break;
				}
				break;
			default:
				break;
			}
			return type == ir::width::b1 ? "std::uint8_t" : render::type_name( type );
		}

		std::uint32_t record_field_bytes( ir::width type )
		{
			return ( ir::bit_count( type ) + 7 ) / 8;
		}

		void record_layouts( std::string& output, std::string_view prefix,
		    const structure::record_plan& records )
		{
			std::vector<std::uint32_t> fields;
			for ( std::size_t layout = 0; layout < records.layouts.size(); ++layout )
			{
				std::string name( prefix );
				name += "record";
				name += render::decimal( layout );
				output += "    struct ";
				output += name;
				output += "\n    {\n";
				fields.clear();
				std::uint32_t position = 0;
				for ( const auto& field : records.layouts[ layout ].fields )
				{
					if ( field.offset > position )
					{
						output += "        std::uint8_t pad_";
						output += render::decimal( position );
						output += '[';
						output
						    += render::decimal( field.offset - position );
						output += "];\n";
					}
					output += "        ";
					output += record_field_type( field.type, field.element );
					output += " field_";
					output += render::decimal( field.offset );
					output += ";\n";
					fields.push_back( field.offset );
					position = field.offset + record_field_bytes( field.type );
				}
				output += "    };\n";
				for ( const auto offset : fields )
				{
					output += "    static_assert(offsetof(";
					output += name;
					output += ", field_";
					output += render::decimal( offset );
					output += ") == ";
					output += render::decimal( offset );
					output += ");\n";
				}
				output += '\n';
			}
		}

		class readable_body
		{
		public:
			readable_body( render::context& renderer, const ir::kernel& kernel,
			    const structure::fold_plan& plan,
			    std::span<const render::local_kind> locals,
			    structure::structured_body body, const structure::record_plan& records )
			    : renderer_( renderer )
			    , kernel_( kernel )
			    , plan_( plan )
			    , locals_( locals )
			    , body_( std::move( body ) )
			    , records_( records )
			{
				sites_.reserve( plan.at_statement.size() );
				for ( const auto& site : plan.at_statement )
				{
					sites_.push_back(
					    { site.statement, site.variable, site.value } );
				}
				renamed_.reserve( plan.redirects.size() );
				for ( const auto& redirect : plan.redirects )
				{
					renamed_.push_back(
					    { redirect.statement, redirect.from, redirect.to } );
				}
				auto& nodes = body_.nodes;
				if ( kernel.results.empty() && !nodes.empty()
				    && nodes.back().kind == structure::node_kind::statement
				    && !statement( nodes.back().statement ).guard
				    && std::holds_alternative<ir::return_statement>(
				        statement( nodes.back().statement ).operation ) )
				{
					nodes.pop_back();
				}
				place_declarations();
			}

			void render( std::string& output, std::string_view prefix,
			    std::string_view memory, std::string_view prologue )
			{
				std::string draft;
				render_with( draft, prefix, memory, prologue );
				constexpr std::string_view identifier
				    = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ01234567"
				      "89_";
				// The draft and each accepted name stay put until the scan is done.
				names_.resize( kernel_.variables.size() );
				std::set<std::string_view> taken;
				for ( std::size_t index = 0; index < draft.size(); )
				{
					if ( identifier.find( draft[ index ] )
					    == std::string_view::npos )
					{
						++index;
						continue;
					}
					const auto end = std::min(
					    draft.find_first_not_of( identifier, index ),
					    draft.size() );
					// Number literals and member names cannot collide with locals.
					const bool member = index > 0
					    && ( draft[ index - 1 ] == '.'
					        || ( draft[ index - 1 ] == '>' && index > 1
					            && draft[ index - 2 ] == '-' ) );
					if ( !member
					    && ( draft[ index ] < '0' || draft[ index ] > '9' ) )
					{
						taken.insert( std::string_view( draft ).substr(
						    index, end - index ) );
					}
					index = end;
				}
				for ( std::size_t index = 0;
				    index < kernel_.variable_names.size() && index < names_.size();
				    ++index )
				{
					if ( auto name = source_name(
					         kernel_.variable_names[ index ], prefix, taken ) )
					{
						names_[ index ] = std::move( *name );
						taken.insert( names_[ index ] );
					}
				}
				name_indices( prefix, taken );
				render_with( output, prefix, memory, prologue );
			}

		private:
			struct scope
			{
				std::size_t parent{};
				std::size_t index{};
				std::size_t depth{};
				bool loop{};
				// (Node index, variable), in emission order.
				std::vector<std::pair<std::size_t, std::uint32_t>> before;
			};

			struct place
			{
				std::size_t scope{};
				std::size_t index{};

				bool operator==( const place& ) const = default;
			};

			enum class declaration_kind : std::uint8_t
			{
				none,
				// Value-initialized at the start of the function.
				top,
				// Value-initialized before the node at `where`.
				before,
				// Declared by the assignment at `where`.
				initialized,
			};

			struct declaration
			{
				declaration_kind kind{};
				place where;
			};

			struct jump
			{
				place from;
				ir::label_id label;
			};

			const ir::statement& statement( std::size_t index ) const
			{
				return kernel_.statements[ index ];
			}

			std::optional<ir::expression_id> site(
			    std::size_t index, std::uint32_t variable ) const
			{
				for ( const auto& entry : plan_.at_statement )
				{
					if ( entry.statement == index
					    && entry.variable == variable )
					{
						return entry.value;
					}
				}
				return plan_.at_variable[ variable ];
			}

			void expand( ir::expression_id root, place where )
			{
				pending_.push_back( root );
				while ( !pending_.empty() )
				{
					const auto id = pending_.back();
					pending_.pop_back();
					const auto& value = kernel_.expressions[ id.index ];
					if ( const auto* read
					    = std::get_if<ir::variable_read>( &value.operation ) )
					{
						if ( const auto replaced
						    = plan_.at_read[ id.index ] )
						{
							pending_.push_back( *replaced );
						}
						else if ( const auto propagated
						    = plan_.at_variable[ read->variable.index ] )
						{
							pending_.push_back( *propagated );
						}
						else
						{
							mention( read->variable.index, where );
						}
						continue;
					}
					static_cast<void>( structure::children( value, pending_ ) );
				}
			}

			void read_at( std::size_t index, std::uint32_t variable, place where )
			{
				if ( const auto value = site( index, variable ) )
				{
					expand( *value, where );
				}
				else
				{
					mention( variable, where );
				}
			}

			void reads( std::size_t index, place where )
			{
				const auto& current = statement( index );
				if ( current.guard )
				{
					read_at( index, current.guard->predicate.index, where );
				}
				if ( std::holds_alternative<ir::return_statement>(
				         current.operation ) )
				{
					for ( const auto value : kernel_.results )
					{
						read_at( index, value.index, where );
					}
				}
				for ( const auto root : plan_.effects[ index ].roots )
				{
					expand( root, where );
				}
				for ( const auto variable : plan_.effects[ index ].reads )
				{
					mention( variable, where );
				}
			}

			std::uint32_t written( std::size_t index, std::uint32_t variable ) const
			{
				for ( const auto& redirect : plan_.redirects )
				{
					if ( redirect.statement == index
					    && redirect.from == variable )
					{
						return redirect.to;
					}
				}
				return variable;
			}

			// Staged calls need a separate declaration for the asm output operand.
			std::optional<std::uint32_t> initializes( std::size_t index ) const
			{
				const auto& current = statement( index );
				if ( current.guard )
				{
					return std::nullopt;
				}
				if ( const auto* assign
				    = std::get_if<ir::assign>( &current.operation ) )
				{
					return assign->destination.index;
				}
				const auto result
				    = [ & ]( const auto& call ) -> std::optional<std::uint32_t>
				{
					if ( call.staging || call.results.size() != 1 )
					{
						return std::nullopt;
					}
					return written( index, call.results.front().index );
				};
				if ( const auto* call
				    = std::get_if<ir::call>( &current.operation ) )
				{
					return result( *call );
				}
				if ( const auto* call
				    = std::get_if<ir::indirect_call>( &current.operation ) )
				{
					return result( *call );
				}
				return std::nullopt;
			}

			struct first_mention
			{
				place where;
				bool write{};
			};

			void mention( std::uint32_t variable, place where, bool write = false )
			{
				// A read anywhere of a texture channel, including before its fetch in
				// emission order, keeps that channel's copy.
				if ( !write && !lane_variables_.empty()
				    && std::ranges::binary_search( lane_variables_, variable ) )
				{
					read_lanes_.push_back( variable );
				}
				// A use after a counted loop needs the register outside the header.
				declarations_[ variable ].kind = declaration_kind::none;
				auto& first = first_[ variable ];
				if ( !first )
				{
					// Reads precede writes at each statement, so a first write
					// cannot reference its own destination.
					first = first_mention{ where, write };
					return;
				}
				const auto shared = common( first->where, where );
				if ( shared != first->where )
				{
					first = first_mention{ shared, false };
				}
			}

			place up( place where ) const
			{
				return {
				    scopes_[ where.scope ].parent, scopes_[ where.scope ].index };
			}

			place common( place left, place right ) const
			{
				while ( scopes_[ left.scope ].depth > scopes_[ right.scope ].depth )
				{
					left = up( left );
				}
				while ( scopes_[ right.scope ].depth > scopes_[ left.scope ].depth )
				{
					right = up( right );
				}
				while ( left.scope != right.scope )
				{
					left = up( left );
					right = up( right );
				}
				return { left.scope, std::min( left.index, right.index ) };
			}

			// The index in scope `target` of the node containing `where`, if any.
			std::optional<std::size_t> within( place where, std::size_t target ) const
			{
				while ( scopes_[ where.scope ].depth > scopes_[ target ].depth )
				{
					where = up( where );
				}
				return where.scope == target ? std::optional( where.index )
				                             : std::nullopt;
			}

			std::size_t open_scope(
			    const std::vector<structure::node>& nodes, place owner, bool loop )
			{
				const auto depth
				    = scopes_.empty() ? 0 : scopes_[ owner.scope ].depth + 1;
				scopes_.push_back( { owner.scope, owner.index, depth, loop, {} } );
				sequences_.push_back( &nodes );
				return scopes_.size() - 1;
			}

			std::size_t scope_of( const std::vector<structure::node>& nodes ) const
			{
				return static_cast<std::size_t>(
				    std::ranges::find( sequences_, &nodes ) - sequences_.begin() );
			}

			void condition_mentions( const structure::condition& test, place where )
			{
				read_at( test.statement,
				    statement( test.statement ).guard->predicate.index, where );
			}

			// The residency flag is not a texture channel.
			[[nodiscard]] bool texture_lane(
			    std::size_t index, std::uint32_t variable ) const
			{
				if ( lane_variables_.empty()
				    || !std::ranges::binary_search( lane_variables_, variable ) )
				{
					return false;
				}
				const auto* fetch = std::get_if<ir::texture_fetch>(
				    &statement( index ).operation );
				return fetch && render::texture_function( *fetch )
				    && std::ranges::any_of( fetch->destinations,
				        [ variable ]( std::optional<ir::variable_id> destination )
				        { return destination && destination->index == variable; } );
			}

			void collect(
			    const std::vector<structure::node>& nodes, std::size_t current )
			{
				for ( std::size_t index = 0; index < nodes.size(); ++index )
				{
					const auto& item = nodes[ index ];
					const place where{ current, index };
					switch ( item.kind )
					{
					case structure::node_kind::statement:
						reads( item.statement, where );
						for ( const auto variable :
						    plan_.effects[ item.statement ].writes )
						{
							const auto target
							    = written( item.statement, variable );
							if ( texture_lane(
							         item.statement, target ) )
							{
								lanes_.push_back(
								    { target, where } );
								continue;
							}
							mention( target, where, true );
						}
						for ( const auto label :
						    plan_.effects[ item.statement ].targets )
						{
							jumps_.push_back( { where, label } );
						}
						break;
					case structure::node_kind::label:
						labels_.emplace_back( item.label, where );
						break;
					case structure::node_kind::conditional:
						condition_mentions( item.test, where );
						collect( item.first,
						    open_scope( item.first, where, false ) );
						collect( item.second,
						    open_scope( item.second, where, false ) );
						break;
					case structure::node_kind::loop:
					{
						const auto counter
						    = item.loop == structure::loop_kind::counted
						    ? initializes( item.statement )
						    : std::nullopt;
						if ( counter )
						{
							reads( item.statement, where );
						}
						const bool local = counter && !first_[ *counter ];
						if ( counter )
						{
							// A register stride must be visible in the header,
							// even if also written inside the loop.
							reads( item.step, where );
						}
						if ( item.loop != structure::loop_kind::infinite )
						{
							condition_mentions( item.test, where );
						}
						collect( item.first,
						    open_scope( item.first, where, true ) );
						if ( local )
						{
							declarations_[ *counter ] = {
							    declaration_kind::initialized, where };
						}
						break;
					}
					case structure::node_kind::jump:
						jumps_.push_back( { where, item.label } );
						break;
					case structure::node_kind::exit:
						for ( const auto value : kernel_.results )
						{
							mention( value.index, where );
						}
						break;
					case structure::node_kind::break_loop:
					case structure::node_kind::continue_loop:
						break;
					}
				}
			}

			const structure::node& node_at( place where ) const
			{
				return ( *sequences_[ where.scope ] )[ where.index ];
			}

			// A jump into a declaration's scope past it is ill-formed C++.
			bool bypassed( const declaration& declared ) const
			{
				const auto after = [ & ]( std::size_t index )
				{
					return declared.kind == declaration_kind::initialized
					    ? index > declared.where.index
					    : index >= declared.where.index;
				};
				for ( const auto& edge : jumps_ )
				{
					const auto target = std::ranges::find( labels_, edge.label,
					    &std::pair<ir::label_id, place>::first );
					if ( target == labels_.end() )
					{
						continue;
					}
					const auto landing
					    = within( target->second, declared.where.scope );
					if ( !landing || !after( *landing ) )
					{
						continue;
					}
					const auto source
					    = within( edge.from, declared.where.scope );
					if ( !source || !after( *source ) )
					{
						return true;
					}
				}
				return false;
			}

			void place_declarations()
			{
				// Defer channel declarations until all reads are known. Unused
				// channels need neither a register nor a copy from the fetch result.
				lane_variables_.clear();
				lanes_.clear();
				read_lanes_.clear();
				elided_.clear();
				for ( std::size_t index = 0; index < kernel_.statements.size();
				    ++index )
				{
					const auto* fetch = std::get_if<ir::texture_fetch>(
					    &statement( index ).operation );
					if ( !fetch || !render::texture_function( *fetch ) )
					{
						continue;
					}
					for ( const auto destination : fetch->destinations )
					{
						if ( destination )
						{
							lane_variables_.push_back(
							    destination->index );
						}
					}
				}
				std::ranges::sort( lane_variables_ );
				lane_variables_.erase(
				    std::ranges::unique( lane_variables_ ).begin(),
				    lane_variables_.end() );
				first_.assign( kernel_.variables.size(), std::nullopt );
				declarations_.assign( kernel_.variables.size(), {} );
				open_scope( body_.nodes, {}, false );
				collect( body_.nodes, 0 );
				std::ranges::sort( read_lanes_ );
				for ( const auto& [ variable, where ] : lanes_ )
				{
					if ( std::ranges::binary_search( read_lanes_, variable ) )
					{
						mention( variable, where, true );
					}
					else
					{
						elided_.push_back( variable );
					}
				}
				std::ranges::sort( elided_ );
				elided_.erase(
				    std::ranges::unique( elided_ ).begin(), elided_.end() );
				for ( std::uint32_t variable = 0; variable < first_.size();
				    ++variable )
				{
					if ( !first_[ variable ]
					    || declarations_[ variable ].kind
					        == declaration_kind::initialized )
					{
						continue;
					}
					auto& declared = declarations_[ variable ];
					declared.where = first_[ variable ]->where;
					auto& where = declared.where;
					const auto& item = node_at( where );
					if ( first_[ variable ]->write
					    && item.kind == structure::node_kind::statement
					    && initializes( item.statement ) == variable )
					{
						declared.kind = declaration_kind::initialized;
					}
					else if ( body_.irreducible )
					{
						declared = { declaration_kind::top, {} };
						continue;
					}
					else
					{
						declared.kind = declaration_kind::before;
						// A loop-carried value must outlive every iteration.
						for ( auto current = where.scope; current != 0;
						    current = scopes_[ current ].parent )
						{
							if ( scopes_[ current ].loop )
							{
								where = { scopes_[ current ].parent,
								    scopes_[ current ].index };
							}
						}
					}
					if ( bypassed( declared ) )
					{
						declared = { declaration_kind::top, {} };
					}
					else if ( declared.kind == declaration_kind::before )
					{
						scopes_[ where.scope ].before.emplace_back(
						    where.index, variable );
					}
				}
				for ( auto& current : scopes_ )
				{
					std::ranges::sort( current.before );
				}
			}

			static void indent( std::string& output, std::size_t depth )
			{
				output.append( 4 * depth, ' ' );
			}

			std::string_view local_type( std::uint32_t variable ) const
			{
				const auto type = kernel_.variables[ variable ];
				if ( locals_[ variable ] == render::local_kind::floating )
				{
					return type == ir::width::b64 ? "double" : "float";
				}
				return render::type_name( type );
			}

			void declare( std::string& output, std::uint32_t variable )
			{
				output += local_type( variable );
				output += ' ';
				renderer_.name( 'r', variable );
			}

			void condition( const structure::condition& test )
			{
				auto& output = renderer_.output();
				const auto& guard = *statement( test.statement ).guard;
				const bool negated = guard.negated != test.negated;
				renderer_.set_statement( test.statement );
				const auto replacement
				    = renderer_.replacement( guard.predicate.index );
				if ( !replacement )
				{
					if ( negated )
					{
						output += '!';
					}
					renderer_.read( guard.predicate.index );
				}
				else
				{
					render::predicate( renderer_, *replacement, negated );
				}
				renderer_.set_statement( std::nullopt );
			}

			void statement_line( std::size_t index, place where, std::size_t depth )
			{
				auto& output = renderer_.output();
				const auto& current = statement( index );
				indent( output, depth );
				if ( current.guard )
				{
					output += "if (";
					condition( { index, false } );
					output += ") ";
				}
				renderer_.set_statement( index );
				if ( const auto variable = initializes( index ); variable
				    && declarations_[ *variable ].kind
				        == declaration_kind::initialized
				    && declarations_[ *variable ].where == where )
				{
					output += local_type( *variable );
					output += ' ';
				}
				std::visit( [ & ]( const auto& operation )
				    { emit_statement( renderer_, operation ); },
				    current.operation );
				renderer_.set_statement( std::nullopt );
				output += ";\n";
			}

			// Single jumps follow their condition on the same line.
			bool simple( const std::vector<structure::node>& nodes ) const
			{
				if ( nodes.size() != 1 )
				{
					return false;
				}
				const auto& item = nodes.front();
				switch ( item.kind )
				{
				case structure::node_kind::break_loop:
				case structure::node_kind::continue_loop:
				case structure::node_kind::jump:
				case structure::node_kind::exit:
					return true;
				case structure::node_kind::statement:
					return !statement( item.statement ).guard
					    && std::holds_alternative<ir::return_statement>(
					        statement( item.statement ).operation );
				default:
					return false;
				}
			}

			void jump_line( const structure::node& item )
			{
				auto& output = renderer_.output();
				switch ( item.kind )
				{
				case structure::node_kind::break_loop:
					output += "break;\n";
					break;
				case structure::node_kind::continue_loop:
					output += "continue;\n";
					break;
				case structure::node_kind::jump:
					output += "goto ";
					renderer_.name( 'l', item.label.index );
					output += ";\n";
					break;
				case structure::node_kind::exit:
					emit_statement( renderer_, ir::return_statement{} );
					output += ";\n";
					break;
				case structure::node_kind::statement:
					renderer_.set_statement( item.statement );
					emit_statement( renderer_, ir::return_statement{} );
					renderer_.set_statement( std::nullopt );
					output += ";\n";
					break;
				default:
					std::unreachable();
				}
			}

			void block( const std::vector<structure::node>& nodes, std::size_t depth )
			{
				auto& output = renderer_.output();
				indent( output, depth );
				output += "{\n";
				sequence( nodes, depth + 1 );
				indent( output, depth );
				output += '}';
			}

			bool declares_first( const std::vector<structure::node>& nodes ) const
			{
				const auto& before = scopes_[ scope_of( nodes ) ].before;
				return !before.empty() && before.front().first == 0;
			}

			void conditional( const structure::node& item, std::size_t depth )
			{
				auto& output = renderer_.output();
				output += "if (";
				condition( item.test );
				output += ')';
				if ( simple( item.first ) && item.second.empty() )
				{
					output += ' ';
					jump_line( item.first.front() );
					return;
				}
				output += '\n';
				block( item.first, depth );
				output += '\n';
				if ( item.second.empty() )
				{
					return;
				}
				indent( output, depth );
				if ( item.second.size() == 1
				    && item.second.front().kind == structure::node_kind::conditional
				    && !declares_first( item.second ) )
				{
					output += "else ";
					conditional( item.second.front(), depth );
					return;
				}
				output += "else\n";
				block( item.second, depth );
				output += '\n';
			}

			void loop_step( std::size_t index )
			{
				const auto& step
				    = std::get<ir::assign>( statement( index ).operation );
				const auto value
				    = renderer_.replaced( step.value ).value_or( step.value );
				const auto& operation = renderer_.at( value ).operation;
				const auto update = [ & ]( const auto* binary, bool increment )
				{
					if ( !binary )
					{
						return false;
					}
					const auto* read = std::get_if<ir::variable_read>(
					    &renderer_.at( binary->left ).operation );
					if ( !read || renderer_.replaced( binary->left )
					    || read->variable.index
					        != written( index, step.destination.index ) )
					{
						return false;
					}
					const auto amount = renderer_.literal( binary->right );
					if ( amount == 1 )
					{
						renderer_.output() += increment ? "++" : "--";
					}
					renderer_.name( 'r', step.destination.index );
					if ( amount != 1 )
					{
						renderer_.output() += increment ? " += " : " -= ";
						const auto type = renderer_.at( value ).type;
						const bool short_step = renderer_.readable()
						    && amount
						    && ( type == ir::width::b32
						        || ( type == ir::width::b64
						            && *amount <= 0xffff'ffff ) );
						if ( short_step )
						{
							renderer_.output()
							    += render::decimal( *amount );
							renderer_.output() += 'u';
						}
						else
						{
							renderer_.value( binary->right );
						}
					}
					return true;
				};
				if ( !update( std::get_if<ir::add>( &operation ), true )
				    && !update( std::get_if<ir::subtract>( &operation ), false ) )
				{
					emit_statement( renderer_, step );
				}
			}

			void sequence(
			    const std::vector<structure::node>& nodes, std::size_t depth )
			{
				auto& output = renderer_.output();
				const auto scope = scope_of( nodes );
				const auto& before = scopes_[ scope ].before;
				auto next = before.begin();
				for ( std::size_t index = 0; index < nodes.size(); ++index )
				{
					const place where{ scope, index };
					while ( next != before.end() && next->first == index )
					{
						indent( output, depth );
						declare( output, next->second );
						output += "{};\n";
						++next;
					}
					const auto& item = nodes[ index ];
					switch ( item.kind )
					{
					case structure::node_kind::statement:
						statement_line( item.statement, where, depth );
						break;
					case structure::node_kind::label:
						renderer_.name( 'l', item.label.index );
						output += ":;\n";
						break;
					case structure::node_kind::conditional:
						indent( output, depth );
						conditional( item, depth );
						break;
					case structure::node_kind::loop:
						indent( output, depth );
						switch ( item.loop )
						{
						case structure::loop_kind::infinite:
							output += "for (;;)\n";
							break;
						case structure::loop_kind::pre_test:
							output += "while (";
							condition( item.test );
							output += ")\n";
							break;
						case structure::loop_kind::post_test:
							output += "do\n";
							break;
						case structure::loop_kind::counted:
						{
							output += "for (";
							const auto& initial = std::get<ir::assign>(
							    statement( item.statement ).operation );
							const auto& declared
							    = declarations_[ initial.destination
							            .index ];
							if ( declared.kind
							        == declaration_kind::initialized
							    && declared.where == where )
							{
								output += render::type_name(
								    kernel_.variables[ initial
								            .destination.index ] );
								output += ' ';
							}
							renderer_.set_statement( item.statement );
							emit_statement( renderer_, initial );
							renderer_.set_statement( std::nullopt );
							output += "; ";
							condition( item.test );
							output += "; ";
							renderer_.set_statement( item.step );
							loop_step( item.step );
							renderer_.set_statement( std::nullopt );
							output += ")\n";
							break;
						}
						}
						block( item.first, depth );
						if ( item.loop == structure::loop_kind::post_test )
						{
							output += " while (";
							condition( item.test );
							output += ");";
						}
						output += '\n';
						break;
					default:
						indent( output, depth );
						jump_line( item );
						break;
					}
				}
			}

			// Even a top-level statement can be skipped by a jump.
			bool unconditional( std::size_t index ) const
			{
				for ( const auto& node : body_.nodes )
				{
					if ( node.kind == structure::node_kind::jump )
					{
						return false;
					}
					if ( node.kind == structure::node_kind::statement
					    && node.statement == index )
					{
						return true;
					}
				}
				return false;
			}

			// An axis name implies the register holds that index on every path.
			void name_indices(
			    std::string_view prefix, std::set<std::string_view>& taken )
			{
				if ( body_.irreducible )
				{
					return;
				}
				constexpr std::string_view axes[]{
				    "index_x", "index_y", "index_z" };
				for ( std::size_t definition = 0;
				    definition < kernel_.statements.size(); ++definition )
				{
					const auto& candidate = kernel_.statements[ definition ];
					const auto* assign
					    = std::get_if<ir::assign>( &candidate.operation );
					if ( !assign || candidate.guard
					    || !unconditional( definition ) )
					{
						continue;
					}
					const auto variable = assign->destination.index;
					if ( variable >= kernel_.variable_names.size()
					    || !autogenerated_register(
					        kernel_.variable_names[ variable ] ) )
					{
						continue;
					}
					// The shape is cheap to reject; the writer scan is not.
					if ( !structure::linear_index_axis(
					         kernel_, plan_, assign->value ) )
					{
						continue;
					}
					const auto index = structure::stored_linear_index_of(
					    kernel_, plan_, variable );
					if ( !index || index->statement != definition )
					{
						continue;
					}
					auto name = source_name(
					    axes[ static_cast<std::size_t>( index->axis ) ], prefix,
					    taken );
					if ( !name )
					{
						continue;
					}
					if ( !names_[ variable ].empty() )
					{
						taken.erase(
						    std::string_view( names_[ variable ] ) );
					}
					names_[ variable ] = std::move( *name );
					taken.insert( names_[ variable ] );
				}
			}

			void render_with( std::string& output, std::string_view prefix,
			    std::string_view memory, std::string_view prologue )
			{
				renderer_.set_output( output );
				renderer_.set_readable( { plan_.at_read, plan_.at_variable, sites_,
				    names_, renamed_, locals_, elided_, {}, &records_ } );
				if ( !records_.layouts.empty() )
				{
					renderer_.require_helper(
					    render::write_cstddef_include, ir::width::b1 );
				}
				output += "{\n";
				record_layouts( output, prefix, records_ );
				output += prologue;
				output += memory;
				bool declared = !memory.empty();
				for ( std::uint32_t variable = 0; variable < declarations_.size();
				    ++variable )
				{
					if ( declarations_[ variable ].kind
					    == declaration_kind::top )
					{
						output += "    ";
						declare( output, variable );
						output += "{};\n";
						declared = true;
					}
				}
				if ( declared && !body_.nodes.empty() )
				{
					output += '\n';
				}
				sequence( body_.nodes, 1 );
				output += "}\n";
				renderer_.set_readable( {} );
			}

			render::context& renderer_;
			const ir::kernel& kernel_;
			const structure::fold_plan& plan_;
			std::span<const render::local_kind> locals_;
			structure::structured_body body_;
			const structure::record_plan& records_;
			std::vector<render::read_site> sites_;
			std::vector<render::renamed_write> renamed_;
			std::vector<std::string> names_;
			std::vector<scope> scopes_;
			std::vector<const std::vector<structure::node>*> sequences_;
			std::vector<std::optional<first_mention>> first_;
			std::vector<ir::expression_id> pending_;
			std::vector<std::pair<ir::label_id, place>> labels_;
			std::vector<jump> jumps_;
			std::vector<declaration> declarations_;
			// Channels of texture fetches rendered as CUDA functions, sorted.
			std::vector<std::uint32_t> lane_variables_;
			std::vector<std::uint32_t> elided_;
			std::vector<std::uint32_t> read_lanes_;
			std::vector<std::pair<std::uint32_t, place>> lanes_;
		};

		constexpr std::size_t line_limit = 140;

		void limit_lines( render::context& renderer, const ir::kernel& kernel,
		    structure::fold_plan& plan, std::span<const render::local_kind> locals )
		{
			std::vector<render::renamed_write> renamed;
			renamed.reserve( plan.redirects.size() );
			for ( const auto& redirect : plan.redirects )
			{
				renamed.push_back(
				    { redirect.statement, redirect.from, redirect.to } );
			}
			std::vector<render::read_site> sites;
			sites.reserve( plan.at_statement.size() );
			std::string scratch;
			const auto measure = [ & ]( std::size_t index, const auto& draw )
			{
				// Unfolding can only erase statement sites.
				if ( sites.size() != plan.at_statement.size() )
				{
					sites.clear();
					for ( const auto& site : plan.at_statement )
					{
						sites.push_back(
						    { site.statement, site.variable, site.value } );
					}
				}
				scratch.clear();
				renderer.set_output( scratch );
				renderer.set_readable( { plan.at_read, plan.at_variable, sites, {},
				    renamed, locals, {}, true } );
				renderer.set_statement( index );
				draw();
				renderer.set_statement( std::nullopt );
				renderer.set_readable( {} );
				return scratch.size();
			};
			std::vector<std::size_t> first;
			std::vector<std::size_t> next;
			std::vector<std::size_t> uses;
			for ( auto index = kernel.statements.size(); index-- > 0; )
			{
				const auto& statement = kernel.statements[ index ];
				while ( !plan.removed[ index ] )
				{
					const auto length = measure( index,
					    [ & ]
					    {
						    if ( statement.guard )
						    {
							    renderer.read(
							        statement.guard->predicate.index );
						    }
						    std::visit( [ & ]( const auto& operation )
						        { emit_statement( renderer, operation ); },
						        statement.operation );
					    } );
					if ( length <= line_limit || plan.folds.empty() )
					{
						break;
					}
					// Index by use on the first long line. Link in original fold
					// order to keep the same tie break for equal lengths.
					if ( first.empty() )
					{
						first.assign(
						    kernel.statements.size(), plan.folds.size() );
						next.resize( plan.folds.size() );
						for ( auto fold = plan.folds.size(); fold-- > 0; )
						{
							next[ fold ] = std::exchange(
							    first[ plan.folds[ fold ].use ], fold );
						}
					}
					if ( first[ index ] == plan.folds.size() )
					{
						break;
					}
					// Extract the largest folded expression that fits on its own line;
					// failing that the smallest one, which is split further in turn.
					uses.clear();
					uses.push_back( index );
					std::optional<std::size_t> chosen;
					std::size_t chosen_length = 0;
					bool fits = false;
					for ( std::size_t position = 0; position < uses.size();
					    ++position )
					{
						for ( auto fold = first[ uses[ position ] ];
						    fold != plan.folds.size(); fold = next[ fold ] )
						{
							const auto& candidate = plan.folds[ fold ];
							if ( !plan.removed[ candidate.definition ] )
							{
								continue;
							}
							uses.push_back( candidate.definition );
							const auto& assignment = std::get<
							    ir::assign>( kernel
							        .statements[ candidate.definition ]
							        .operation );
							const auto size
							    = measure( candidate.definition,
							        [ & ]
							        {
								        renderer.assigned_value(
								            assignment );
							        } );
							const bool candidate_fits
							    = size <= line_limit;
							if ( !chosen || ( candidate_fits && !fits )
							    || ( candidate_fits == fits
							        && ( fits
							                ? size > chosen_length
							                : size < chosen_length ) ) )
							{
								chosen = fold;
								chosen_length = size;
								fits = candidate_fits;
							}
						}
					}
					if ( !chosen )
					{
						break;
					}
					structure::unfold( plan, *chosen );
				}
			}
		}

		bool emit_readable_body( render::context& renderer, const ir::kernel& kernel,
		    std::string_view prefix, std::string_view memory, std::string& output,
		    std::string_view prologue )
		{
			auto plan = structure::plan( kernel );
			if ( !plan )
			{
				return false;
			}
			const auto locals = floating_locals( kernel, *plan );
			limit_lines( renderer, kernel, *plan, locals );
			// One plan for both the name-scanning draft and the final body.
			const auto records = structure::records( kernel, *plan );
			readable_body body( renderer, kernel, *plan, locals,
			    structure::structure( kernel, *plan ), records );
			body.render( output, prefix, memory, prologue );
			renderer.set_output( output );
			return true;
		}

		void emit_body( render::context& renderer, const ir::kernel& kernel,
		    std::string_view prefix, std::size_t local_base, std::string& output,
		    bool readable, std::string_view prologue = {} )
		{
			std::string memory;
			for ( std::size_t variable = 0; variable < kernel.memory_variables.size();
			    ++variable )
			{
				if ( function_scope( kernel.memory_variables[ variable ] ) )
				{
					memory += "    ";
					declare_memory( kernel.memory_variables[ variable ],
					    std::string( prefix ) + 's'
					        + render::decimal( local_base + variable ),
					    memory );
				}
			}
			if ( readable
			    && emit_readable_body(
			        renderer, kernel, prefix, memory, output, prologue ) )
			{
				return;
			}
			output += "{\n";
			output += prologue;
			std::size_t index = 0;
			for ( const auto type : kernel.variables )
			{
				output += "    ";
				output += render::type_name( type );
				output += ' ';
				renderer.name( 'r', index++ );
				output += "{};\n";
			}
			output += memory;
			const bool declared = !kernel.variables.empty() || !memory.empty();
			if ( declared )
			{
				output += '\n';
			}

			for ( const auto& statement : kernel.statements )
			{
				if ( !std::holds_alternative<ir::label>( statement.operation ) )
				{
					output += "    ";
				}
				if ( statement.guard )
				{
					output += "if (";
					if ( statement.guard->negated )
					{
						output += '!';
					}
					renderer.name( 'r', statement.guard->predicate.index );
					output += ") ";
				}
				std::visit( [ & ]( const auto& operation )
				    { emit_statement( renderer, operation ); },
				    statement.operation );
				output += ";\n";
			}
			const bool returns = !kernel.statements.empty()
			    && !kernel.statements.back().guard
			    && std::holds_alternative<ir::return_statement>(
			        kernel.statements.back().operation );
			if ( !kernel.results.empty() && !returns )
			{
				output += "    ";
				emit_statement( renderer, ir::return_statement{} );
				output += ";\n";
			}
			output += "}\n";
		}

		[[nodiscard]] std::string_view builtin_name( char code )
		{
			switch ( code )
			{
			case 'v':
				return "void";
			case 'b':
				return "bool";
			case 'c':
				return "char";
			case 'a':
				return "signed char";
			case 'h':
				return "unsigned char";
			case 's':
				return "short";
			case 't':
				return "unsigned short";
			case 'i':
				return "int";
			case 'j':
				return "unsigned int";
			case 'l':
				return "long";
			case 'm':
				return "unsigned long";
			case 'x':
				return "long long";
			case 'y':
				return "unsigned long long";
			case 'f':
				return "float";
			case 'd':
				return "double";
			default:
				return {};
			}
		}

		[[nodiscard]] bool qualifier( char code )
		{
			return code == 'r' || code == 'V' || code == 'K';
		}

		// Itanium C++ ABI <bare-function-type> limited to builtin types, pointers, and
		// cv/restrict qualifiers with substitutions; each type is returned expanded
		// (without substitutions).
		class mangled_parameters
		{
		public:
			explicit mangled_parameters( std::string_view text )
			    : text_( text )
			{
			}

			std::optional<std::vector<std::string>> parse()
			{
				std::vector<std::string> result;
				if ( text_ == "v" )
				{
					return result;
				}
				while ( position_ < text_.size() )
				{
					auto type = parse_type();
					if ( !type )
					{
						return std::nullopt;
					}
					result.push_back( std::move( *type ) );
				}
				if ( result.empty() )
				{
					return std::nullopt;
				}
				return result;
			}

		private:
			std::optional<std::string> parse_type()
			{
				if ( position_ == text_.size() )
				{
					return std::nullopt;
				}
				const char code = text_[ position_ ];
				if ( !builtin_name( code ).empty() )
				{
					++position_;
					return std::string( 1, code );
				}
				if ( code == 'S' )
				{
					return substitution();
				}
				std::string head;
				if ( code == 'P' )
				{
					head = "P";
					++position_;
				}
				else
				{
					for ( const char ordered : { 'r', 'V', 'K' } )
					{
						if ( position_ < text_.size()
						    && text_[ position_ ] == ordered )
						{
							head += ordered;
							++position_;
						}
					}
					if ( head.empty()
					    || ( position_ < text_.size()
					        && qualifier( text_[ position_ ] ) ) )
					{
						return std::nullopt;
					}
				}
				auto inner = parse_type();
				if ( !inner )
				{
					return std::nullopt;
				}
				candidates_.push_back( head + *inner );
				return candidates_.back();
			}

			// `S_` names the first candidate, `S<base-36 n>_` candidate n + 1.
			std::optional<std::string> substitution()
			{
				++position_;
				std::size_t index = 0;
				if ( position_ < text_.size() && text_[ position_ ] != '_' )
				{
					std::size_t value = 0;
					while (
					    position_ < text_.size() && text_[ position_ ] != '_' )
					{
						const char digit = text_[ position_++ ];
						if ( digit >= '0' && digit <= '9' )
						{
							value = value * 36
							    + static_cast<std::size_t>(
							        digit - '0' );
						}
						else if ( digit >= 'A' && digit <= 'Z' )
						{
							value = value * 36
							    + static_cast<std::size_t>(
							        digit - 'A' )
							    + 10;
						}
						else
						{
							return std::nullopt;
						}
						if ( value >= candidates_.size() )
						{
							return std::nullopt;
						}
					}
					index = value + 1;
				}
				if ( position_ == text_.size() || index >= candidates_.size() )
				{
					return std::nullopt;
				}
				++position_;
				return candidates_[ index ];
			}

			std::string_view text_;
			std::size_t position_{};
			std::vector<std::string> candidates_;
		};

		class parameter_mangler
		{
		public:
			std::string mangle( std::span<const std::string> types )
			{
				if ( types.empty() )
				{
					return "v";
				}
				for ( const auto& type : types )
				{
					encode( type );
				}
				return std::move( output_ );
			}

		private:
			void encode( std::string_view type )
			{
				if ( type.size() == 1 )
				{
					output_ += type;
					return;
				}
				if ( const auto found = std::ranges::find( dictionary_, type );
				    found != dictionary_.end() )
				{
					output_ += 'S';
					if ( const auto index = found - dictionary_.begin();
					    index != 0 )
					{
						output_ += base36(
						    static_cast<std::size_t>( index ) - 1 );
					}
					output_ += '_';
					return;
				}
				const auto head = type.front() == 'P'
				    ? std::size_t{ 1 }
				    : type.find_first_not_of( "rVK" );
				output_ += type.substr( 0, head );
				encode( type.substr( head ) );
				dictionary_.emplace_back( type );
			}

			static std::string base36( std::size_t value )
			{
				constexpr std::string_view digits
				    = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
				std::string result;
				do
				{
					result.insert( result.begin(), digits[ value % 36 ] );
					value /= 36;
				} while ( value != 0 );
				return result;
			}

			std::string output_;
			std::vector<std::string> dictionary_;
		};

		std::string spell( std::string_view type )
		{
			if ( type.size() == 1 )
			{
				return std::string( builtin_name( type.front() ) );
			}
			if ( type.front() == 'P' )
			{
				return spell( type.substr( 1 ) ) + '*';
			}
			const auto head = type.find_first_not_of( "rVK" );
			auto result = spell( type.substr( head ) );
			for ( const char code : type.substr( 0, head ) )
			{
				result += code == 'K' ? " const"
				    : code == 'V'     ? " volatile"
				                      : " __restrict__";
			}
			return result;
		}

		// Size of a top-level parameter type whose width does not depend on the host
		// data model; zero for others (bool values outside 0/1 would not round-trip).
		unsigned parameter_bits( std::string_view type )
		{
			if ( type.front() == 'P' )
			{
				return 64;
			}
			switch ( type.front() )
			{
			case 'c':
			case 'a':
			case 'h':
				return 8;
			case 's':
			case 't':
				return 16;
			case 'i':
			case 'j':
			case 'f':
				return 32;
			case 'x':
			case 'y':
			case 'd':
				return 64;
			default:
				return 0;
			}
		}

		std::string aggregate_name( std::string_view prefix, const ir::parameter& value )
		{
			return std::string( prefix ) + 'b' + render::decimal( value.size_bytes )
			    + '_' + render::decimal( value.alignment );
		}

		// In an external ABI descriptor b8 always denotes an array, even for one byte.
		void external_type(
		    std::string& output, std::string_view prefix, const ir::parameter& parameter )
		{
			if ( parameter.type == ir::width::b8 )
			{
				output += aggregate_name( prefix, parameter );
			}
			else
			{
				output += render::type_name( parameter.type );
			}
		}

		void native_signature( const ir::kernel& function, std::string_view prefix,
		    std::string_view name, std::string& output )
		{
			const auto& abi = *function.external_abi;
			output += has_link_symbol( function ) ? "extern \"C\" __device__ "
			                                      : "static __device__ __noinline__ ";
			if ( abi.result )
			{
				external_type( output, prefix, *abi.result );
			}
			else
			{
				output += "void";
			}
			output += ' ';
			output += name;
			output += '(';
			for ( std::size_t index = 0; index < abi.parameters.size(); ++index )
			{
				if ( index != 0 )
				{
					output += ", ";
				}
				external_type( output, prefix, abi.parameters[ index ] );
				if ( !function.external )
				{
					output += ' ';
					output += prefix;
					output += 'a';
					output += render::decimal( index );
				}
			}
			output += ')';
		}

		// A native entry point for an exported or addressed definition. The body and all
		// ordinary direct calls still use the original flattened signature.
		void emit_native_body( const ir::kernel& function, std::string_view prefix,
		    std::size_t index, std::string& output )
		{
			const auto& abi = *function.external_abi;
			output += "\n{\n";
			std::size_t chunk = 0;
			for ( std::size_t slot = 0; slot < abi.parameters.size(); ++slot )
			{
				const auto& parameter = abi.parameters[ slot ];
				if ( parameter.type != ir::width::b8 )
				{
					++chunk;
					continue;
				}
				for ( std::size_t offset = 0; offset < parameter.size_bytes;
				    offset += 8 )
				{
					const auto number = render::decimal( chunk );
					output += "    ";
					output += render::type_name(
					    function.parameters[ chunk ].type );
					output += ' ';
					output += prefix;
					output += 'p';
					output += number;
					output += "{};\n    memcpy(&";
					output += prefix;
					output += 'p';
					output += number;
					output += ", ";
					output += prefix;
					output += 'a';
					output += render::decimal( slot );
					output += ".b + ";
					output += render::decimal( offset );
					output += ", ";
					output += render::decimal( std::min<std::size_t>(
					    8, parameter.size_bytes - offset ) );
					output += ");\n";
					++chunk;
				}
			}

			const bool pack = abi.result && abi.result->type == ir::width::b8;
			output += "    ";
			if ( pack )
			{
				output += "const auto ";
				output += prefix;
				output += "result = ";
			}
			else if ( abi.result )
			{
				output += "return ";
			}
			output += prefix;
			output += 'f';
			output += render::decimal( index );
			output += '(';
			chunk = 0;
			for ( std::size_t slot = 0; slot < abi.parameters.size(); ++slot )
			{
				const auto& parameter = abi.parameters[ slot ];
				const bool array = parameter.type == ir::width::b8;
				for ( std::size_t offset = 0; offset < parameter.size_bytes;
				    offset += 8 )
				{
					if ( chunk != 0 )
					{
						output += ", ";
					}
					output += prefix;
					output += array ? 'p' : 'a';
					output += render::decimal( array ? chunk : slot );
					++chunk;
				}
			}
			output += ");\n";
			if ( pack )
			{
				output += "    ";
				output += aggregate_name( prefix, *abi.result );
				output += ' ';
				output += prefix;
				output += "bytes;\n";
				for ( std::size_t offset = 0; offset < abi.result->size_bytes;
				    offset += 8 )
				{
					output += "    memcpy(";
					output += prefix;
					output += "bytes.b + ";
					output += render::decimal( offset );
					output += ", &";
					output += prefix;
					output += "result";
					if ( function.results.size() > 1 )
					{
						output += ".v";
						output += render::decimal( offset / 8 );
					}
					output += ", ";
					output += render::decimal( std::min<std::size_t>(
					    8, abi.result->size_bytes - offset ) );
					output += ");\n";
				}
				output += "    return ";
				output += prefix;
				output += "bytes;\n";
			}
			output += "}\n";
		}

		void emit_adapter( const ir::kernel& function, std::string_view prefix,
		    std::size_t index, std::string& output, std::span<const ir::width> results,
		    std::string_view target = {} )
		{
			const auto& abi = *function.external_abi;
			const bool indirect = !target.empty();
			emit_signature( function, prefix, index, output, results, target );
			output += "\n{\n";

			std::size_t chunk = 0;
			for ( const auto& parameter : abi.parameters )
			{
				if ( parameter.type != ir::width::b8 )
				{
					++chunk;
					continue;
				}
				const auto slot = render::decimal( chunk );
				output += "    ";
				output += aggregate_name( prefix, parameter );
				output += ' ';
				output += prefix;
				output += 'a';
				output += slot;
				output += ";\n";
				for ( std::size_t offset = 0; offset < parameter.size_bytes;
				    offset += 8 )
				{
					output += "    memcpy(";
					output += prefix;
					output += 'a';
					output += slot;
					output += ".b + ";
					output += render::decimal( offset );
					output += ", &";
					output += prefix;
					output += 'p';
					output += render::decimal( chunk++ );
					output += ", ";
					output += render::decimal( std::min<std::size_t>(
					    8, parameter.size_bytes - offset ) );
					output += ");\n";
				}
			}

			const bool unpack = abi.result && abi.result->type == ir::width::b8;
			output += "    ";
			if ( unpack )
			{
				output += "const auto ";
				output += prefix;
				output += "bytes = ";
			}
			else if ( abi.result )
			{
				output += "return ";
			}
			if ( indirect )
			{
				output += prefix;
				output += "target";
			}
			else
			{
				output += function.name;
			}
			output += '(';
			chunk = 0;
			for ( const auto& parameter : abi.parameters )
			{
				if ( chunk != 0 )
				{
					output += ", ";
				}
				output += prefix;
				output += parameter.type == ir::width::b8 ? 'a' : 'p';
				output += render::decimal( chunk );
				chunk
				    += ( static_cast<std::size_t>( parameter.size_bytes ) + 7 ) / 8;
			}
			output += ");\n";
			if ( unpack )
			{
				// Copy into individual fields, not the potentially padded result struct.
				output += "    ";
				render::result_type( output, prefix, results );
				output += ' ';
				output += prefix;
				output += "result{};\n";
				for ( std::size_t offset = 0; offset < abi.result->size_bytes;
				    offset += 8 )
				{
					output += "    memcpy(&";
					output += prefix;
					output += "result";
					if ( results.size() > 1 )
					{
						output += ".v";
						output += render::decimal( offset / 8 );
					}
					output += ", ";
					output += prefix;
					output += "bytes.b + ";
					output += render::decimal( offset );
					output += ", ";
					output += render::decimal( std::min<std::size_t>(
					    8, abi.result->size_bytes - offset ) );
					output += ");\n";
				}
				output += "    return ";
				output += prefix;
				output += "result;\n";
			}
			output += "}\n";
		}

		// A demangled declaration must mangle back to the exact PTX symbol.
		struct kernel_name
		{
			std::string identifier;
			bool external_c{};
			bool generated{};
			std::vector<std::string> parameter_types;
		};

		std::optional<kernel_name> demangle( const ir::kernel& kernel )
		{
			std::string_view text = kernel.name;
			if ( !text.starts_with( "_Z" ) || text.size() < 3 )
			{
				return std::nullopt;
			}
			text.remove_prefix( 2 );
			std::size_t length{};
			const auto parsed
			    = std::from_chars( text.data(), text.data() + text.size(), length );
			const auto digits = static_cast<std::size_t>( parsed.ptr - text.data() );
			if ( parsed.ec != std::errc{} || text.front() == '0'
			    || length > text.size() - digits )
			{
				return std::nullopt;
			}
			const auto source = text.substr( digits, length );
			const auto encoded = text.substr( digits + length );
			auto types = mangled_parameters( encoded ).parse();
			if ( !valid_entry_name( source ) || !types
			    || parameter_mangler().mangle( *types ) != encoded
			    || types->size() != kernel.parameters.size() )
			{
				return std::nullopt;
			}
			kernel_name result{ std::string( source ), false, false, {} };
			for ( std::size_t index = 0; index < types->size(); ++index )
			{
				const auto& type = ( *types )[ index ];
				const auto& parameter = kernel.parameters[ index ];
				if ( parameter.aggregate()
				    || parameter_bits( type ) != ir::bit_count( parameter.type ) )
				{
					return std::nullopt;
				}
				result.parameter_types.push_back( spell( type ) );
			}
			return result;
		}

		void kernel_declaration( const ir::kernel& kernel, const kernel_name& name,
		    std::string_view prefix, render::context& renderer, std::string& output,
		    std::string& prologue )
		{
			if ( name.external_c )
			{
				output += "extern \"C\" ";
			}
			output += "__global__ void ";
			// __block_size__ already fixes the thread count. Only add launch bounds
			// for a minimum occupancy; CUDA cannot combine them with __maxnreg__.
			if ( kernel.max_threads
			    && ( !kernel.cluster_block_threads || kernel.min_blocks ) )
			{
				output += "__launch_bounds__(";
				output += render::decimal( *kernel.max_threads );
				if ( kernel.min_blocks || kernel.max_cluster_rank )
				{
					output += ", ";
					output
					    += render::decimal( kernel.min_blocks.value_or( 0 ) );
				}
				if ( kernel.max_cluster_rank )
				{
					output += ", ";
					output += render::decimal( *kernel.max_cluster_rank );
				}
				output += ") ";
			}
			else if ( kernel.max_registers )
			{
				output += "__maxnreg__(";
				output += render::decimal( *kernel.max_registers );
				output += ") ";
			}
			const auto dimensions = [ &output ]( const auto& shape )
			{
				output += render::decimal( shape[ 0 ] );
				output += ", ";
				output += render::decimal( shape[ 1 ] );
				output += ", ";
				output += render::decimal( shape[ 2 ] );
			};
			if ( kernel.cluster_block_threads )
			{
				output += "__block_size__((";
				dimensions( *kernel.cluster_block_threads );
				output += "), (";
				dimensions( *kernel.cluster_shape );
				output += ")) ";
			}
			else if ( kernel.explicit_cluster )
			{
				output += "__cluster_dims__(";
				if ( kernel.cluster_shape )
				{
					dimensions( *kernel.cluster_shape );
				}
				output += ") ";
			}
			output += name.identifier;
			output += '(';
			prologue.clear();
			const bool typed = !name.parameter_types.empty();
			const bool readable_parameters = renderer.readable_parameters();
			// Native float parameters convert to bits at the read site.
			std::vector<bool> read_parameter;
			if ( typed && readable_parameters )
			{
				read_parameter.assign( kernel.parameters.size(), false );
				for ( const auto& expression : kernel.expressions )
				{
					if ( const auto* read = std::get_if<ir::parameter_read>(
					         &expression.operation );
					    read && read->parameter.index < read_parameter.size() )
					{
						read_parameter[ read->parameter.index ] = true;
					}
				}
			}
			for ( std::size_t index = 0; index < kernel.parameters.size(); ++index )
			{
				if ( index != 0 )
				{
					output += ", ";
				}
				const auto& parameter = kernel.parameters[ index ];
				const auto type = render::type_name( parameter.type );
				// Only grid constants keep the `.param` address that PTX `mov` takes.
				if ( parameter.grid_constant )
				{
					output += "__grid_constant__ ";
				}
				const auto declared
				    = typed ? name.parameter_types[ index ] : std::string();
				const bool floating = renderer.floating_parameter(
				    static_cast<std::uint32_t>( index ) );
				// A `.ptr` parameter keeps a generic `void*` spelling: its pointee
				// element, constness, and alignment are not part of the value.
				const bool pointer = renderer.pointer_parameter(
				    static_cast<std::uint32_t>( index ) );
				output += typed ? declared
				    : floating
				    ? std::string(
				          parameter.type == ir::width::b64 ? "double" : "float" )
				    : pointer               ? std::string( "void*" )
				    : parameter.aggregate() ? aggregate_name( prefix, parameter )
				                            : std::string( type );
				output += parameter.grid_constant ? " const " : " ";
				renderer.parameter_name( index );
				if ( !typed )
				{
					continue;
				}
				if ( readable_parameters
				    && ( floating || !read_parameter[ index ] ) )
				{
					continue;
				}
				prologue += "    const ";
				prologue += type;
				prologue += ' ';
				prologue += prefix;
				prologue += 'p';
				prologue += render::decimal( index );
				prologue += " = ";
				const auto argument
				    = std::string( prefix ) + 'a' + render::decimal( index );
				if ( declared == "float" )
				{
					prologue += "__float_as_uint(" + argument + ')';
				}
				else if ( declared == "double" )
				{
					prologue
					    += "static_cast<std::uint64_t>(__double_as_longlong("
					    + argument + "))";
				}
				else
				{
					prologue += declared.ends_with( '*' ) ? "reinterpret_cast<"
					                                      : "static_cast<";
					prologue += type;
					prologue += ">(" + argument + ')';
				}
				prologue += ";\n";
			}
		}

		void emit_kernel( const ir::kernel& kernel, const kernel_name& name,
		    std::string_view prefix, std::string& output, render::helper_registry& helpers,
		    render::symbol_table symbols, bool readable )
		{
			render::context renderer( kernel, prefix, output, helpers, symbols,
			    name.parameter_types, readable );
			if ( name.generated )
			{
				output += "// PTX entry ";
				output += kernel.name;
				output += '\n';
			}
			std::string prologue;
			kernel_declaration( kernel, name, prefix, renderer, output, prologue );
			output += ")\n";
			if ( kernel.mma_throughput )
			{
				prologue
				    += "    asm volatile(\".pragma \\\"mma_throughput\\\";\");\n";
			}
			if ( kernel.enable_smem_spilling )
			{
				prologue += "    asm volatile(\".pragma "
				            "\\\"enable_smem_spilling\\\";\");\n";
			}
			emit_body( renderer, kernel, prefix, symbols.local_base, output, readable,
			    prologue );
		}

		std::expected<std::vector<kernel_name>, diagnostic> kernel_names(
		    const ir::module& module )
		{
			std::vector<kernel_name> result;
			result.reserve( module.kernels.size() );
			for ( const auto& kernel : module.kernels )
			{
				if ( valid_entry_name( kernel.name ) )
				{
					result.push_back( { kernel.name, true, false, {} } );
				}
				else if ( auto demangled = demangle( kernel ) )
				{
					result.push_back( std::move( *demangled ) );
				}
				else if ( kernel.name.starts_with( "_Z" ) )
				{
					result.push_back( { {}, false, true, {} } );
				}
				else
				{
					return std::unexpected( diagnostic{ kernel.name_span,
					    "entry name cannot be represented as a non-reserved "
					    "CUDA C++ "
					    "identifier" } );
				}
			}
			for ( auto& name : result )
			{
				if ( name.external_c || name.generated )
				{
					continue;
				}
				const bool clashes
				    = std::ranges::any_of( result,
				          [ & ]( const kernel_name& other )
				          {
					          return other.external_c
					              && other.identifier == name.identifier;
				          } )
				    || std::ranges::any_of( module.memory_variables,
				        [ & ]( const ir::memory_variable& variable )
				        { return variable.name == name.identifier; } )
				    || std::ranges::any_of( module.functions,
				        [ & ]( const ir::kernel& function )
				        {
					        return function.exported
					            && function.name == name.identifier;
				        } );
				if ( clashes )
				{
					name = { {}, false, true, {} };
				}
			}
			return result;
		}
	}

	std::expected<std::string, diagnostic> emit_cuda(
	    const ir::module& module, emit_options options )
	{
		auto kernels = kernel_names( module );
		if ( !kernels )
		{
			return std::unexpected( std::move( kernels.error() ) );
		}

		std::string prefix = "kd_";
		const auto taken = [ & ]
		{
			return std::ranges::any_of( *kernels,
			           [ & ]( const kernel_name& kernel )
			           {
				           return !kernel.generated
				               && kernel.identifier.starts_with( prefix );
			           } )
			    || std::ranges::any_of( module.memory_variables,
			        [ & ]( const auto& variable )
			        {
				        return valid_entry_name( variable.name )
				            && variable.name.starts_with( prefix );
			        } )
			    || std::ranges::any_of( module.functions,
			        [ & ]( const ir::kernel& function )
			        {
				        return function.name.starts_with( prefix )
				            && has_link_symbol( function );
			        } );
		};
		while ( taken() )
		{
			prefix.insert( prefix.size() - 1, 1, 'x' );
		}
		for ( std::size_t index = 0; index < kernels->size(); ++index )
		{
			if ( ( *kernels )[ index ].generated )
			{
				( *kernels )[ index ].identifier
				    = prefix + 'k' + render::decimal( index );
			}
		}

		const auto external_name = []( std::string_view name )
		{
			constexpr std::string_view identifier
			    = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_";
			return valid_entry_name( name )
			    || ( name.size() > 1 && name.front() == '_'
			        && name.find_first_not_of( identifier ) == std::string_view::npos );
		};
		for ( const auto& function : module.functions )
		{
			if ( function.external && !external_name( function.name ) )
			{
				return std::unexpected( diagnostic{ function.name_span,
				    "external function name cannot be represented as a CUDA C++ "
				    "identifier" } );
			}
		}
		// Resolve all uses before spelling symbols in static initializers. Only
		// functions actually used through the native ABI need a local wrapper.
		std::vector<bool> addressed( module.kernels.size() );
		std::vector<bool> referenced(
		    options.readable ? module.memory_variables.size() : 0 );
		std::vector<bool> native( module.functions.size() );
		std::vector<bool> indirect_adapters( module.functions.size() );
		std::set<std::vector<ir::width>> result_structs;
		const auto mark_initializers = [ & ]( const ir::memory_variable& variable )
		{
			for ( const auto& address : variable.addresses )
			{
				if ( address.kernel )
				{
					addressed[ address.target ] = true;
				}
				else if ( address.function )
				{
					native[ address.target ] = true;
				}
				else if ( address.target < referenced.size() )
				{
					referenced[ address.target ] = true;
				}
			}
		};
		std::ranges::for_each( module.memory_variables, mark_initializers );
		for ( const auto* group : { &module.functions, &module.kernels } )
		{
			for ( const auto& kernel : *group )
			{
				std::ranges::for_each( kernel.memory_variables, mark_initializers );
				for ( const auto& expression : kernel.expressions )
				{
					if ( const auto* address
					    = std::get_if<ir::function_address>(
					        &expression.operation ) )
					{
						( address->kernel ? addressed
						                  : native )[ address->function ]
						    = true;
					}
					else if ( const auto* symbol
					    = std::get_if<ir::symbol_address>(
					        &expression.operation );
					    symbol && symbol->variable < referenced.size() )
					{
						referenced[ symbol->variable ] = true;
					}
				}
				if ( kernel.results.size() > 1 )
				{
					result_structs.insert( result_types( kernel ) );
				}
				for ( const auto& statement : kernel.statements )
				{
					if ( const auto* direct
					    = std::get_if<ir::call>( &statement.operation );
					    direct && direct->staging )
					{
						native[ direct->function ] = true;
					}
					const auto* call = std::get_if<ir::indirect_call>(
					    &statement.operation );
					if ( call && call->abi_function && !call->staging )
					{
						native[ *call->abi_function ] = true;
						indirect_adapters[ *call->abi_function ] = true;
					}
					if ( call && call->result_types.size() > 1 )
					{
						result_structs.insert( call->result_types );
					}
				}
			}
		}
		std::vector<std::string> function_names;
		function_names.reserve( module.functions.size() );
		for ( std::size_t index = 0; index < module.functions.size(); ++index )
		{
			const auto& function = module.functions[ index ];
			const bool linked = has_link_symbol( function );
			native[ index ] = function.external_abi && ( linked || native[ index ] );
			function_names.push_back( linked
			        ? function.name
			        : prefix + ( native[ index ] ? "abi" : "f" )
			            + render::decimal( index ) );
		}
		std::vector<std::string> names;
		names.reserve( module.memory_variables.size() );
		for ( std::size_t index = 0; index < module.memory_variables.size(); ++index )
		{
			const auto& variable = module.memory_variables[ index ];
			if ( variable.external && variable.space != ir::address_space::shared
			    && !valid_entry_name( variable.name ) )
			{
				return std::unexpected( diagnostic{ variable.name_span,
				    "external variable name cannot be represented as a CUDA C++ "
				    "identifier" } );
			}
			names.push_back( !variable.unified && valid_entry_name( variable.name )
			        ? variable.name
			        : prefix + 'g' + render::decimal( index ) );
		}
		std::vector<std::string> kernel_identifiers;
		kernel_identifiers.reserve( kernels->size() );
		for ( const auto& kernel : *kernels )
		{
			kernel_identifiers.push_back( kernel.identifier );
		}
		std::vector<std::size_t> function_bases;
		std::vector<std::size_t> kernel_bases;
		std::size_t locals = 0;
		std::string declarations;
		// Address initializers name functions and kernels, so they follow their
		// declarations; body-scope ones may name module ones, so they come last.
		std::string address_declarations;
		std::string local_address_declarations;
		for ( auto* group : { &module.functions, &module.kernels } )
		{
			auto& bases = group == &module.functions ? function_bases : kernel_bases;
			for ( const auto& kernel : *group )
			{
				bases.push_back( locals );
				std::vector<std::string> visible;
				for ( const auto& variable : kernel.memory_variables )
				{
					const auto name = prefix + 's' + render::decimal( locals );
					if ( !variable.addresses.empty() )
					{
						if ( visible.empty() )
						{
							visible = names;
							for ( std::size_t local = 0;
							    local < kernel.memory_variables.size();
							    ++local )
							{
								visible.push_back( prefix + 's'
								    + render::decimal(
								        bases.back() + local ) );
							}
						}
						declare_address_initialized( variable, name,
						    prefix + "initializer_s"
						        + render::decimal( locals ),
						    visible, function_names, kernel_identifiers,
						    local_address_declarations );
					}
					else if ( !function_scope( variable ) )
					{
						declare_memory( variable, name, declarations );
					}
					++locals;
				}
			}
		}
		for ( std::size_t index = 0; index < module.memory_variables.size(); ++index )
		{
			const auto& variable = module.memory_variables[ index ];
			if ( options.readable && !referenced[ index ] && variable.internal_linkage
			    && !variable.external && !variable.managed && !variable.unified
			    && variable.initializer.empty() && variable.addresses.empty() )
			{
				continue;
			}
			if ( variable.addresses.empty() )
			{
				declare_memory( variable, names[ index ], declarations );
			}
			else
			{
				declare_address_initialized( variable, names[ index ],
				    prefix + "initializer" + render::decimal( index ), names,
				    function_names, kernel_identifiers, address_declarations );
			}
		}
		address_declarations += local_address_declarations;

		// Struct definitions and member reads must use the same layout.
		const auto layouts = options.readable ? structure::recover_parameters( module )
		                                      : structure::parameter_layouts{};

		std::string output = "#include <cstdint>\n";
		if ( !declarations.empty() )
		{
			output += '\n';
			output += declarations;
		}
		for ( const auto& types : result_structs )
		{
			output += '\n';
			render::result_struct( output, prefix, types );
		}
		std::set<std::pair<std::uint32_t, std::uint32_t>> aggregates;
		for ( const auto& kernel : module.kernels )
		{
			for ( const auto& parameter : kernel.parameters )
			{
				if ( parameter.aggregate() )
				{
					aggregates.emplace(
					    parameter.size_bytes, parameter.alignment );
				}
			}
		}
		const auto collect_external = [ & ]( const ir::parameter& parameter )
		{
			if ( parameter.type == ir::width::b8 )
			{
				aggregates.emplace( parameter.size_bytes, parameter.alignment );
			}
		};
		for ( std::size_t index = 0; index < module.functions.size(); ++index )
		{
			if ( native[ index ] )
			{
				const auto& abi = module.functions[ index ].external_abi;
				std::ranges::for_each( abi->parameters, collect_external );
				if ( abi->result )
				{
					collect_external( *abi->result );
				}
			}
		}
		render::helper_registry helpers;
		if ( !layouts.empty() )
		{
			helpers.require( render::write_cstddef_include, ir::width::b1 );
		}
		for ( const auto& [ size, alignment ] : aggregates )
		{
			const auto name
			    = aggregate_name( prefix, { ir::width::b8, size, alignment } );
			const auto layout = layouts.find( std::pair{ size, alignment } );
			output += "\nstruct alignas(";
			output += render::decimal( alignment );
			output += ") ";
			output += name;
			if ( layout == layouts.end() || layout->second.empty() )
			{
				output += "\n{\n    std::uint8_t b[";
				output += render::decimal( size );
				output += "];\n};\n";
				continue;
			}
			output += "\n{\n";
			std::uint32_t cursor{};
			for ( const auto& field : layout->second )
			{
				if ( field.offset > cursor )
				{
					output += "    std::uint8_t pad_";
					output += render::decimal( cursor );
					output += '[';
					output += render::decimal( field.offset - cursor );
					output += "];\n";
				}
				output += "    ";
				output += render::type_name( field.type );
				output += " field_";
				output += render::decimal( field.offset );
				output += ";\n";
				cursor = field.offset + ( ir::bit_count( field.type ) + 7 ) / 8;
			}
			if ( cursor < size )
			{
				output += "    std::uint8_t pad_";
				output += render::decimal( cursor );
				output += '[';
				output += render::decimal( size - cursor );
				output += "];\n";
			}
			output += "};\n";
			output += "static_assert(sizeof(";
			output += name;
			output += ") == ";
			output += render::decimal( size );
			output += ");\nstatic_assert(alignof(";
			output += name;
			output += ") == ";
			output += render::decimal( alignment );
			output += ");\n";
			for ( const auto& field : layout->second )
			{
				output += "static_assert(offsetof(";
				output += name;
				output += ", field_";
				output += render::decimal( field.offset );
				output += ") == ";
				output += render::decimal( field.offset );
				output += ");\n";
			}
		}
		if ( !module.functions.empty() )
		{
			output += '\n';
			for ( std::size_t index = 0; index < module.functions.size(); ++index )
			{
				const auto& function = module.functions[ index ];
				const auto results = result_types( function );
				if ( !function.external || !native[ index ] )
				{
					emit_signature( function, prefix, index, output, results );
					output += ";\n";
				}
				if ( !native[ index ] )
				{
					continue;
				}
				helpers.require( render::write_cstring_include, ir::width::b8 );
				const auto& name = function_names[ index ];
				native_signature( function, prefix, name, output );
				if ( function.external )
				{
					output += ";\n";
					emit_adapter( function, prefix, index, output, results );
				}
				else
				{
					emit_native_body( function, prefix, index, output );
				}
				if ( indirect_adapters[ index ] )
				{
					emit_adapter(
					    function, prefix, index, output, results, name );
				}
			}
		}
		const auto symbols = [ & ]( std::size_t base )
		{
			return render::symbol_table{ module.memory_variables, names, base,
			    function_names, kernel_identifiers, module.functions, &layouts };
		};
		std::string kernel_declarations;
		for ( std::size_t index = 0; index < module.kernels.size(); ++index )
		{
			if ( !addressed[ index ] )
			{
				continue;
			}
			const auto& kernel = module.kernels[ index ];
			const auto& name = ( *kernels )[ index ];
			render::context renderer( kernel, prefix, kernel_declarations, helpers,
			    symbols( kernel_bases[ index ] ), name.parameter_types,
			    options.readable );
			std::string prologue;
			kernel_declaration(
			    kernel, name, prefix, renderer, kernel_declarations, prologue );
			kernel_declarations += ");\n";
		}
		if ( !kernel_declarations.empty() )
		{
			output += '\n';
			output += kernel_declarations;
		}
		if ( !address_declarations.empty() )
		{
			output += '\n';
			output += address_declarations;
		}
		for ( std::size_t index = 0; index < module.functions.size(); ++index )
		{
			const auto& function = module.functions[ index ];
			if ( function.external )
			{
				continue;
			}
			output += '\n';
			render::context renderer(
			    function, prefix, output, helpers, symbols( function_bases[ index ] ) );
			emit_signature( function, prefix, index, output, result_types( function ) );
			output += '\n';
			emit_body( renderer, function, prefix, function_bases[ index ], output,
			    options.readable );
		}
		for ( std::size_t index = 0; index < module.kernels.size(); ++index )
		{
			output += '\n';
			emit_kernel( module.kernels[ index ], ( *kernels )[ index ], prefix, output,
			    helpers, symbols( kernel_bases[ index ] ), options.readable );
		}
		std::string definitions;
		helpers.write( prefix, definitions );
		if ( !definitions.empty() )
		{
			output.insert(
			    std::string_view( "#include <cstdint>\n" ).size(), definitions );
		}
		return output;
	}
}
