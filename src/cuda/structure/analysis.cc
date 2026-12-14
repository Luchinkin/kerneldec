#include "analysis.hh"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <functional>
#include <numeric>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace kerneldec::cuda::structure
{
	// Probe aggregate arity in unevaluated contexts only. A node wider than
	// the supported structured bindings must fail to compile, not lose operands.
	namespace fields
	{
		template <std::size_t> struct any_field
		{
			template <typename Type> operator Type&() const&&;
		};
	}

	namespace
	{
		using fields::any_field;

		template <typename Type, std::size_t... Indices>
		consteval bool constructible( std::index_sequence<Indices...> )
		{
			return requires { Type{ any_field<Indices>{}... }; };
		}

		template <typename Type, std::size_t Count = 16> consteval std::size_t field_count()
		{
			if constexpr ( Count == 0 )
			{
				return 0;
			}
			else if constexpr ( constructible<Type>(
			                        std::make_index_sequence<Count>{} ) )
			{
				return Count;
			}
			else
			{
				return field_count<Type, Count - 1>();
			}
		}

		template <typename Type, typename Visitor>
		void for_each_field( const Type& value, Visitor&& visit )
		{
			constexpr auto count = field_count<Type>();
			if constexpr ( count == 1 )
			{
				const auto& [ a ] = value;
				( visit( a ) );
			}
			else if constexpr ( count == 2 )
			{
				const auto& [ a, b ] = value;
				( visit( a ), visit( b ) );
			}
			else if constexpr ( count == 3 )
			{
				const auto& [ a, b, c ] = value;
				( visit( a ), visit( b ), visit( c ) );
			}
			else if constexpr ( count == 4 )
			{
				const auto& [ a, b, c, d ] = value;
				( visit( a ), visit( b ), visit( c ), visit( d ) );
			}
			else if constexpr ( count == 5 )
			{
				const auto& [ a, b, c, d, e ] = value;
				( visit( a ), visit( b ), visit( c ), visit( d ), visit( e ) );
			}
			else if constexpr ( count == 6 )
			{
				const auto& [ a, b, c, d, e, f ] = value;
				( visit( a ), visit( b ), visit( c ), visit( d ), visit( e ),
				    visit( f ) );
			}
			else if constexpr ( count == 7 )
			{
				const auto& [ a, b, c, d, e, f, g ] = value;
				( visit( a ), visit( b ), visit( c ), visit( d ), visit( e ),
				    visit( f ), visit( g ) );
			}
			else if constexpr ( count == 8 )
			{
				const auto& [ a, b, c, d, e, f, g, h ] = value;
				( visit( a ), visit( b ), visit( c ), visit( d ), visit( e ),
				    visit( f ), visit( g ), visit( h ) );
			}
			else if constexpr ( count == 9 )
			{
				const auto& [ a, b, c, d, e, f, g, h, i ] = value;
				( visit( a ), visit( b ), visit( c ), visit( d ), visit( e ),
				    visit( f ), visit( g ), visit( h ), visit( i ) );
			}
			else if constexpr ( count == 10 )
			{
				const auto& [ a, b, c, d, e, f, g, h, i, j ] = value;
				( visit( a ), visit( b ), visit( c ), visit( d ), visit( e ),
				    visit( f ), visit( g ), visit( h ), visit( i ), visit( j ) );
			}
			else if constexpr ( count == 11 )
			{
				const auto& [ a, b, c, d, e, f, g, h, i, j, k ] = value;
				( visit( a ), visit( b ), visit( c ), visit( d ), visit( e ),
				    visit( f ), visit( g ), visit( h ), visit( i ), visit( j ),
				    visit( k ) );
			}
			else if constexpr ( count == 12 )
			{
				const auto& [ a, b, c, d, e, f, g, h, i, j, k, l ] = value;
				( visit( a ), visit( b ), visit( c ), visit( d ), visit( e ),
				    visit( f ), visit( g ), visit( h ), visit( i ), visit( j ),
				    visit( k ), visit( l ) );
			}
			else if constexpr ( count == 13 )
			{
				const auto& [ a, b, c, d, e, f, g, h, i, j, k, l, m ] = value;
				( visit( a ), visit( b ), visit( c ), visit( d ), visit( e ),
				    visit( f ), visit( g ), visit( h ), visit( i ), visit( j ),
				    visit( k ), visit( l ), visit( m ) );
			}
			else if constexpr ( count == 14 )
			{
				const auto& [ a, b, c, d, e, f, g, h, i, j, k, l, m, n ] = value;
				( visit( a ), visit( b ), visit( c ), visit( d ), visit( e ),
				    visit( f ), visit( g ), visit( h ), visit( i ), visit( j ),
				    visit( k ), visit( l ), visit( m ), visit( n ) );
			}
			else if constexpr ( count == 15 )
			{
				const auto& [ a, b, c, d, e, f, g, h, i, j, k, l, m, n, o ] = value;
				( visit( a ), visit( b ), visit( c ), visit( d ), visit( e ),
				    visit( f ), visit( g ), visit( h ), visit( i ), visit( j ),
				    visit( k ), visit( l ), visit( m ), visit( n ), visit( o ) );
			}
			else if constexpr ( count == 16 )
			{
				const auto& [ a, b, c, d, e, f, g, h, i, j, k, l, m, n, o, p ]
				    = value;
				( visit( a ), visit( b ), visit( c ), visit( d ), visit( e ),
				    visit( f ), visit( g ), visit( h ), visit( i ), visit( j ),
				    visit( k ), visit( l ), visit( m ), visit( n ), visit( o ),
				    visit( p ) );
			}
		}

		template <typename Type> inline constexpr bool optional_field = false;
		template <typename Type>
		inline constexpr bool optional_field<std::optional<Type>> = true;
		template <typename Type> inline constexpr bool sequence_field = false;
		template <typename Type>
		inline constexpr bool sequence_field<std::vector<Type>> = true;
		template <typename Type, std::size_t Size>
		inline constexpr bool sequence_field<std::array<Type, Size>> = true;

		struct collector
		{
			statement_effects& result;
			bool expression{};

			template <typename Type> void operator()( const Type& value )
			{
				if constexpr ( std::is_same_v<Type, ir::expression_id> )
				{
					result.roots.push_back( value );
				}
				else if constexpr ( std::is_same_v<Type, ir::variable_id> )
				{
					result.writes.push_back( value.index );
					result.opaque = result.opaque || expression;
				}
				else if constexpr ( std::is_same_v<Type, ir::label_id> )
				{
					result.targets.push_back( value );
					result.opaque = result.opaque || expression;
				}
				else if constexpr ( std::is_arithmetic_v<Type>
				    || std::is_enum_v<Type>
				    || std::is_same_v<Type, ir::parameter_id>
				    || std::is_same_v<Type, std::string> )
				{
				}
				else if constexpr ( optional_field<Type> )
				{
					if ( value )
					{
						( *this )( *value );
					}
				}
				else if constexpr ( sequence_field<Type> )
				{
					for ( const auto& element : value )
					{
						( *this )( element );
					}
				}
				else if constexpr ( std::is_class_v<Type>
				    && std::is_aggregate_v<Type> )
				{
					for_each_field( value, *this );
				}
				else
				{
					result.opaque = true;
				}
			}
		};

		// Tensor-core operands encode their variable or expression index as a value.
		void collect( const ir::tensor_instruction& operation, statement_effects& result )
		{
			for ( const auto& operand : operation.operands )
			{
				switch ( operand.kind )
				{
				case ir::matrix_operand_kind::output:
					result.writes.push_back(
					    static_cast<std::uint32_t>( operand.value ) );
					break;
				case ir::matrix_operand_kind::input:
					result.roots.push_back( ir::expression_id{
					    static_cast<std::uint32_t>( operand.value ) } );
					break;
				case ir::matrix_operand_kind::immediate:
					break;
				}
			}
		}

		void collect( const ir::warpgroup_statement& operation, statement_effects& result )
		{
			for ( const auto& operand : operation.operands )
			{
				const auto value = static_cast<std::uint32_t>( operand.value );
				switch ( operand.kind )
				{
				case ir::warpgroup_operand_kind::accumulator:
					result.reads.push_back( value );
					result.writes.push_back( value );
					break;
				case ir::warpgroup_operand_kind::input:
				case ir::warpgroup_operand_kind::predicate:
					result.roots.push_back( ir::expression_id{ value } );
					break;
				case ir::warpgroup_operand_kind::immediate:
					break;
				}
			}
		}

		void collect( const ir::tcgen05_instruction& operation, statement_effects& result )
		{
			for ( const auto& operand : operation.operands )
			{
				const auto value = static_cast<std::uint32_t>( operand.value );
				switch ( operand.kind )
				{
				case ir::tcgen05_operand_kind::output:
					result.writes.push_back( value );
					break;
				case ir::tcgen05_operand_kind::input:
				case ir::tcgen05_operand_kind::predicate:
					result.roots.push_back( ir::expression_id{ value } );
					break;
				case ir::tcgen05_operand_kind::immediate:
					break;
				}
			}
		}

		// The fixed-size arrays have compact live prefixes. Padding is not an id.
		template <typename Node>
		void collect( const Node& operation, statement_effects& result )
		{
			collector visit{ result };
			visit( operation.address );
			visit( operation.hints.policy );
			const auto live = static_cast<std::size_t>(
			    operation.count - std::popcount( operation.sinks ) );
			for ( std::size_t index = 0; index < live; ++index )
			{
				if constexpr ( std::is_same_v<Node, ir::vector_load> )
				{
					visit( operation.destinations[ index ] );
				}
				visit( operation.values[ index ] );
			}
		}

		// Node types whose operands cannot be collected by field enumeration.
		template <typename Node>
		inline constexpr bool encoded_operands
		    = std::is_same_v<Node, ir::tensor_instruction>
		    || std::is_same_v<Node, ir::warpgroup_statement>
		    || std::is_same_v<Node, ir::tcgen05_instruction>
		    || std::is_same_v<Node, ir::vector_load>
		    || std::is_same_v<Node, ir::vector_store>;

		enum class value_class : std::uint8_t
		{
			unknown,
			pure,
			// Weak reads may cross each other, but not writes, fences, barriers or calls.
			weak_memory,
			ordered,
		};

		bool stable( ir::builtin kind )
		{
			switch ( kind )
			{
			case ir::builtin::thread_index:
			case ir::builtin::block_dimension:
			case ir::builtin::block_index:
			case ir::builtin::grid_dimension:
			case ir::builtin::lane_index:
			case ir::builtin::lane_mask_equal:
			case ir::builtin::lane_mask_less_equal:
			case ir::builtin::lane_mask_less:
			case ir::builtin::lane_mask_greater_equal:
			case ir::builtin::lane_mask_greater:
			case ir::builtin::cluster_index:
			case ir::builtin::cluster_count:
			case ir::builtin::cluster_block_index:
			case ir::builtin::cluster_block_count:
			case ir::builtin::cluster_block_rank:
			case ir::builtin::cluster_block_rank_count:
				return true;
			default:
				return false;
			}
		}

		bool weak( ir::memory_access access )
		{
			switch ( access )
			{
			case ir::memory_access::weak:
			case ir::memory_access::cache_all:
			case ir::memory_access::cache_global:
			case ir::memory_access::cache_streaming:
			case ir::memory_access::last_use:
			case ir::memory_access::non_coherent:
			case ir::memory_access::cache_all_non_coherent:
			case ir::memory_access::cache_global_non_coherent:
			case ir::memory_access::cache_streaming_non_coherent:
				return true;
			default:
				return false;
			}
		}

		template <typename Node> inline constexpr bool pure_node = false;
		template <> inline constexpr bool pure_node<ir::variable_read> = true;
		template <> inline constexpr bool pure_node<ir::parameter_read> = true;
		template <> inline constexpr bool pure_node<ir::parameter_load> = true;
		template <> inline constexpr bool pure_node<ir::parameter_address> = true;
		template <> inline constexpr bool pure_node<ir::constant> = true;
		template <> inline constexpr bool pure_node<ir::zero_extend> = true;
		template <> inline constexpr bool pure_node<ir::sign_extend> = true;
		template <> inline constexpr bool pure_node<ir::truncate> = true;
		template <> inline constexpr bool pure_node<ir::add> = true;
		template <> inline constexpr bool pure_node<ir::subtract> = true;
		template <> inline constexpr bool pure_node<ir::multiply> = true;
		template <> inline constexpr bool pure_node<ir::multiply_high> = true;
		template <> inline constexpr bool pure_node<ir::bitwise_and> = true;
		template <> inline constexpr bool pure_node<ir::bitwise_or> = true;
		template <> inline constexpr bool pure_node<ir::bitwise_xor> = true;
		template <> inline constexpr bool pure_node<ir::bitwise_not> = true;
		template <> inline constexpr bool pure_node<ir::shift_left> = true;
		template <> inline constexpr bool pure_node<ir::shift_right_logical> = true;
		template <> inline constexpr bool pure_node<ir::shift_right_arithmetic> = true;
		template <> inline constexpr bool pure_node<ir::compare> = true;
		template <> inline constexpr bool pure_node<ir::select> = true;
		template <> inline constexpr bool pure_node<ir::generic_to_space> = true;
		template <> inline constexpr bool pure_node<ir::space_to_generic> = true;
		template <> inline constexpr bool pure_node<ir::space_test> = true;
		template <> inline constexpr bool pure_node<ir::function_address> = true;
		template <> inline constexpr bool pure_node<ir::symbol_address> = true;
		template <> inline constexpr bool pure_node<ir::funnel_shift> = true;
		template <> inline constexpr bool pure_node<ir::population_count> = true;
		template <> inline constexpr bool pure_node<ir::count_leading_zeros> = true;
		template <> inline constexpr bool pure_node<ir::bit_reverse> = true;
		template <> inline constexpr bool pure_node<ir::bit_field_extract> = true;
		template <> inline constexpr bool pure_node<ir::bit_field_insert> = true;
		template <> inline constexpr bool pure_node<ir::byte_permute> = true;
		template <> inline constexpr bool pure_node<ir::find_nth_set> = true;
		template <> inline constexpr bool pure_node<ir::sign_zero_extend> = true;
		template <> inline constexpr bool pure_node<ir::bit_mask> = true;
		template <> inline constexpr bool pure_node<ir::divide> = true;
		template <> inline constexpr bool pure_node<ir::remainder> = true;
		template <> inline constexpr bool pure_node<ir::saturate_signed> = true;
		template <> inline constexpr bool pure_node<ir::dot_product> = true;
		template <> inline constexpr bool pure_node<ir::float_convert> = true;
		template <> inline constexpr bool pure_node<ir::float_round_integral> = true;
		template <> inline constexpr bool pure_node<ir::integer_to_float> = true;
		template <> inline constexpr bool pure_node<ir::float_to_integer> = true;
		template <> inline constexpr bool pure_node<ir::float_flush_subnormal> = true;
		template <> inline constexpr bool pure_node<ir::float_canonicalize_nan> = true;
		template <> inline constexpr bool pure_node<ir::float_clamp_unit> = true;
		template <> inline constexpr bool pure_node<ir::float_compare> = true;
		template <> inline constexpr bool pure_node<ir::float_binary> = true;
		template <> inline constexpr bool pure_node<ir::float_fused_multiply_add> = true;
		template <> inline constexpr bool pure_node<ir::float_unary> = true;
		template <> inline constexpr bool pure_node<ir::float_approximate> = true;
		template <> inline constexpr bool pure_node<ir::float_approximate_divide> = true;
		template <> inline constexpr bool pure_node<ir::float_saturate> = true;
		template <> inline constexpr bool pure_node<ir::float_relu> = true;
		template <> inline constexpr bool pure_node<ir::float_saturate_finite> = true;
		template <> inline constexpr bool pure_node<ir::float_extremum> = true;
		template <> inline constexpr bool pure_node<ir::float_negate> = true;
		template <> inline constexpr bool pure_node<ir::float_absolute> = true;
		template <> inline constexpr bool pure_node<ir::float_pair_binary> = true;
		template <>
		inline constexpr bool pure_node<ir::float_pair_fused_multiply_add> = true;
		template <> inline constexpr bool pure_node<ir::half_arithmetic> = true;
		template <> inline constexpr bool pure_node<ir::half_fused_multiply_add> = true;
		template <> inline constexpr bool pure_node<ir::half_unary> = true;
		template <> inline constexpr bool pure_node<ir::half_extremum> = true;
		template <> inline constexpr bool pure_node<ir::half_compare> = true;
		template <> inline constexpr bool pure_node<ir::narrow_pack> = true;
		template <> inline constexpr bool pure_node<ir::narrow_unpack> = true;
		template <> inline constexpr bool pure_node<ir::tf32_convert> = true;
		template <> inline constexpr bool pure_node<ir::video_scalar> = true;
		template <> inline constexpr bool pure_node<ir::video_multiply_add> = true;
		template <> inline constexpr bool pure_node<ir::video_simd> = true;
		template <> inline constexpr bool pure_node<ir::packed_integer> = true;
		template <> inline constexpr bool pure_node<ir::carryless_multiply_add> = true;
		template <> inline constexpr bool pure_node<ir::wide_pack> = true;
		template <> inline constexpr bool pure_node<ir::wide_half> = true;

		value_class node_class( const ir::expression& value )
		{
			return std::visit(
			    []<typename Node>( const Node& operation )
			    {
				    if constexpr ( std::is_same_v<Node, ir::builtin_read> )
				    {
					    return stable( operation.kind ) ? value_class::pure
					                                    : value_class::ordered;
				    }
				    else if constexpr ( std::is_same_v<Node, ir::load> )
				    {
					    return weak( operation.access )
					        ? value_class::weak_memory
					        : value_class::ordered;
				    }
				    else if constexpr ( pure_node<Node> )
				    {
					    return value_class::pure;
				    }
				    else
				    {
					    return value_class::ordered;
				    }
			    },
			    value.operation );
		}

		bool jump( const ir::statement& statement, const statement_effects& effects )
		{
			return std::holds_alternative<ir::branch>( statement.operation )
			    || !effects.targets.empty();
		}

		class planner
		{
		public:
			explicit planner( const ir::kernel& kernel )
			    : kernel_( kernel )
			    , statements_( kernel.statements )
			{
			}

			std::optional<fold_plan> run()
			{
				result_.effects.reserve( statements_.size() );
				for ( const auto& statement : statements_ )
				{
					result_.effects.push_back( effects( statement ) );
					if ( result_.effects.back().opaque )
					{
						return std::nullopt;
					}
				}
				if ( !count_reads() )
				{
					return std::nullopt;
				}
				result_.at_read.resize( kernel_.expressions.size() );
				result_.at_variable.resize( kernel_.variables.size() );
				result_.removed.assign( statements_.size(), false );
				evaluated_.resize( statements_.size() );
				lazy_.assign( statements_.size(), false );
				std::iota( evaluated_.begin(), evaluated_.end(), std::size_t{ 0 } );
				propagate();
				forward_call_results();
				fold();
				return std::move( result_ );
			}

		private:
			// Reads of every statement (with multiplicity) and of the implicit final
			// return, and the number of references to every expression node.
			bool count_reads()
			{
				reads_.resize( statements_.size() );
				variable_reads_.assign( kernel_.variables.size(), 0 );
				references_.assign( kernel_.expressions.size(), 0 );
				std::vector<ir::expression_id> pending;
				for ( std::size_t index = 0; index < statements_.size(); ++index )
				{
					const auto& statement = statements_[ index ];
					auto& reads = reads_[ index ];
					if ( statement.guard )
					{
						reads.push_back( statement.guard->predicate.index );
					}
					reads.insert( reads.end(),
					    result_.effects[ index ].reads.begin(),
					    result_.effects[ index ].reads.end() );
					if ( std::holds_alternative<ir::return_statement>(
					         statement.operation ) )
					{
						for ( const auto result : kernel_.results )
						{
							reads.push_back( result.index );
						}
					}
					pending.assign( result_.effects[ index ].roots.begin(),
					    result_.effects[ index ].roots.end() );
					while ( !pending.empty() )
					{
						const auto id = pending.back();
						pending.pop_back();
						++references_[ id.index ];
						const auto& value = kernel_.expressions[ id.index ];
						if ( const auto* read
						    = std::get_if<ir::variable_read>(
						        &value.operation ) )
						{
							reads.push_back( read->variable.index );
						}
						else if ( !children( value, pending ) )
						{
							return false;
						}
					}
					for ( const auto variable : reads )
					{
						++variable_reads_[ variable ];
					}
				}
				const bool returns = !statements_.empty()
				    && !statements_.back().guard
				    && std::holds_alternative<ir::return_statement>(
				        statements_.back().operation );
				if ( !returns )
				{
					for ( const auto result : kernel_.results )
					{
						++variable_reads_[ result.index ];
					}
				}
				return true;
			}

			value_class classify( ir::expression_id root )
			{
				classes_.resize( kernel_.expressions.size() );
				std::vector<ir::expression_id> pending{ root };
				value_class result = value_class::pure;
				std::vector<ir::expression_id> operands;
				while ( !pending.empty() )
				{
					const auto id = pending.back();
					pending.pop_back();
					auto& known = classes_[ id.index ];
					if ( known == value_class::unknown )
					{
						known
						    = node_class( kernel_.expressions[ id.index ] );
					}
					result = std::max( result, known );
					operands.clear();
					if ( !children(
					         kernel_.expressions[ id.index ], operands ) )
					{
						return value_class::ordered;
					}
					pending.insert(
					    pending.end(), operands.begin(), operands.end() );
				}
				return result;
			}

			std::vector<std::uint32_t> inputs( ir::expression_id root ) const
			{
				std::vector<std::uint32_t> result;
				std::vector<ir::expression_id> pending{ root };
				while ( !pending.empty() )
				{
					const auto id = pending.back();
					pending.pop_back();
					const auto& value = kernel_.expressions[ id.index ];
					if ( const auto* read
					    = std::get_if<ir::variable_read>( &value.operation ) )
					{
						result.push_back( read->variable.index );
					}
					else
					{
						static_cast<void>( children( value, pending ) );
					}
				}
				return result;
			}

			bool unguarded_assign( std::size_t index, std::uint32_t variable ) const
			{
				const auto& statement = statements_[ index ];
				const auto* assign
				    = std::get_if<ir::assign>( &statement.operation );
				return !statement.guard && assign
				    && assign->destination.index == variable;
			}

			std::optional<std::size_t> single_use(
			    std::size_t definition, std::uint32_t variable ) const
			{
				std::optional<std::size_t> use;
				bool escapes = true;
				bool branched = false;
				for ( auto index = definition + 1; index < statements_.size();
				    ++index )
				{
					const auto& statement = statements_[ index ];
					if ( std::holds_alternative<ir::label>(
					         statement.operation ) )
					{
						break;
					}
					const auto count
					    = std::ranges::count( reads_[ index ], variable );
					if ( count != 0 )
					{
						if ( use || count > 1 )
						{
							return std::nullopt;
						}
						use = index;
					}
					if ( unguarded_assign( index, variable )
					    || ( !statement.guard
					        && std::holds_alternative<ir::return_statement>(
					            statement.operation ) ) )
					{
						escapes = branched;
						break;
					}
					// Any other write (guarded, or by a statement with several possible
					// destinations) may replace the value before its read.
					if ( !use
					    && std::ranges::contains(
					        result_.effects[ index ].writes, variable ) )
					{
						return std::nullopt;
					}
					if ( jump( statement, result_.effects[ index ] ) )
					{
						if ( !statement.guard
						    || !std::holds_alternative<ir::branch>(
						        statement.operation ) )
						{
							break;
						}
						branched = true;
					}
				}
				if ( escapes && variable_reads_[ variable ] != ( use ? 1u : 0u ) )
				{
					return std::nullopt;
				}
				return use;
			}

			// Reads by name require storage even for launch-invariant values.
			void propagate()
			{
				struct usage
				{
					std::size_t last_entry{};
					std::uint32_t writes{};
					bool named{};
					bool read{};
				};
				std::vector<usage> uses( kernel_.variables.size() );
				std::size_t entry = 0;
				for ( std::size_t index = 0; index < statements_.size(); ++index )
				{
					if ( std::holds_alternative<ir::label>(
					         statements_[ index ].operation ) )
					{
						entry = index;
					}
					for ( const auto variable : reads_[ index ] )
					{
						uses[ variable ].last_entry = entry;
					}
					for ( const auto variable :
					    result_.effects[ index ].writes )
					{
						++uses[ variable ].writes;
					}
					for ( const auto variable : result_.effects[ index ].reads )
					{
						uses[ variable ].named = true;
					}
				}
				for ( const auto result : kernel_.results )
				{
					uses[ result.index ].last_entry = entry;
				}
				bool initial = true;
				for ( std::size_t index = 0; index < statements_.size(); ++index )
				{
					const auto& statement = statements_[ index ];
					for ( const auto variable : reads_[ index ] )
					{
						uses[ variable ].read = true;
					}
					if ( std::holds_alternative<ir::label>(
					         statement.operation )
					    || std::holds_alternative<ir::return_statement>(
					        statement.operation )
					    || jump( statement, result_.effects[ index ] ) )
					{
						initial = false;
					}
					const auto* assign
					    = std::get_if<ir::assign>( &statement.operation );
					if ( statement.guard || !assign )
					{
						continue;
					}
					const auto variable = assign->destination.index;
					const auto& value
					    = kernel_.expressions[ assign->value.index ];
					const auto& use = uses[ variable ];
					if ( use.writes != 1 || use.read || use.named
					    || value.type != kernel_.variables[ variable ] )
					{
						continue;
					}
					// A jump to a later label could bypass this definition.
					const bool constant = std::holds_alternative<ir::constant>(
					    value.operation );
					const auto* builtin
					    = std::get_if<ir::builtin_read>( &value.operation );
					const bool leaf = constant
					    || std::holds_alternative<ir::parameter_read>(
					        value.operation )
					    || ( builtin && stable( builtin->kind ) );
					if ( ( initial && leaf )
					    || ( constant && use.last_entry <= index ) )
					{
						result_.at_variable[ variable ] = assign->value;
						result_.removed[ index ] = true;
					}
				}
			}

			// `call ...; y = x;` writes y directly when the copy is x's only read.
			void forward_call_results()
			{
				for ( std::size_t index = 0; index < statements_.size(); ++index )
				{
					const auto& statement = statements_[ index ];
					const std::vector<ir::variable_id>* results = nullptr;
					if ( const auto* call
					    = std::get_if<ir::call>( &statement.operation ) )
					{
						results = &call->results;
					}
					else if ( const auto* call = std::get_if<ir::indirect_call>(
					              &statement.operation ) )
					{
						results = &call->results;
					}
					if ( statement.guard || !results )
					{
						continue;
					}
					std::vector<std::uint32_t> forwarded;
					for ( auto copy = index + 1; copy < statements_.size();
					    ++copy )
					{
						const auto& candidate = statements_[ copy ];
						const auto* assign = std::get_if<ir::assign>(
						    &candidate.operation );
						if ( candidate.guard || !assign )
						{
							break;
						}
						const auto* read = std::get_if<ir::variable_read>(
						    &kernel_.expressions[ assign->value.index ]
						        .operation );
						const auto to = assign->destination.index;
						const auto produced
						    = [ & ]( std::uint32_t variable )
						{
							return std::ranges::contains(
							    *results, ir::variable_id{ variable } );
						};
						if ( !read || !produced( read->variable.index )
						    || produced( to )
						    || std::ranges::contains(
						        forwarded, read->variable.index )
						    || std::ranges::contains( forwarded, to )
						    || kernel_.variables[ to ]
						        != kernel_.variables[ read->variable.index ]
						    || single_use( index, read->variable.index )
						        != copy )
						{
							break;
						}
						forwarded.push_back( read->variable.index );
						forwarded.push_back( to );
						result_.redirects.push_back(
						    { index, read->variable.index, to } );
						result_.effects[ index ].writes.push_back( to );
						result_.removed[ copy ] = true;
					}
				}
			}

			// Beyond guards and return values, substitution needs a single-use
			// read whose statement evaluates all operands before any side effect.
			struct read_site
			{
				bool statement{};
				ir::expression_id node;
				// C++ may skip the operand: a ternary arm, or the value of a logical
				// shift whose count is not an in-range immediate.
				bool lazy{};
			};

			std::optional<read_site> site(
			    std::size_t use, std::uint32_t variable ) const
			{
				const auto& statement = statements_[ use ];
				if ( ( statement.guard
				         && statement.guard->predicate.index == variable )
				    || std::holds_alternative<ir::return_statement>(
				        statement.operation ) )
				{
					return read_site{ true, {} };
				}
				const auto& operation = statement.operation;
				if ( !std::holds_alternative<ir::assign>( operation )
				    && !std::holds_alternative<ir::store>( operation )
				    && !std::holds_alternative<ir::vector_store>( operation )
				    && !std::holds_alternative<ir::call>( operation )
				    && !std::holds_alternative<ir::indirect_call>( operation )
				    && !std::holds_alternative<ir::indexed_branch>( operation ) )
				{
					return std::nullopt;
				}
				std::vector<ir::expression_id> pending(
				    result_.effects[ use ].roots );
				std::vector<bool> skippable( pending.size(), false );
				while ( !pending.empty() )
				{
					const auto id = pending.back();
					const bool lazy = skippable.back();
					pending.pop_back();
					skippable.pop_back();
					const auto& value = kernel_.expressions[ id.index ];
					if ( const auto* read
					    = std::get_if<ir::variable_read>( &value.operation ) )
					{
						if ( read->variable.index == variable )
						{
							return references_[ id.index ] == 1
							    ? std::optional<read_site>(
							          read_site{ false, id, lazy } )
							    : std::nullopt;
						}
						continue;
					}
					const auto first = pending.size();
					static_cast<void>( children( value, pending ) );
					skippable.resize( pending.size(), lazy );
					const auto mark = [ & ]( ir::expression_id operand )
					{
						for ( auto index = first; index < pending.size();
						    ++index )
						{
							if ( pending[ index ] == operand )
							{
								skippable[ index ] = true;
							}
						}
					};
					if ( const auto* choice
					    = std::get_if<ir::select>( &value.operation ) )
					{
						mark( choice->when_true );
						mark( choice->when_false );
					}
					const auto shifted = [ & ]( const auto* shift )
					{
						if ( !shift )
						{
							return;
						}
						const auto* count = std::get_if<ir::constant>(
						    &kernel_.expressions[ shift->amount.index ]
						        .operation );
						if ( !count
						    || count->value >= ir::bit_count( value.type ) )
						{
							mark( shift->value );
						}
					};
					shifted( std::get_if<ir::shift_left>( &value.operation ) );
					shifted( std::get_if<ir::shift_right_logical>(
					    &value.operation ) );
				}
				return std::nullopt;
			}

			bool memory_neutral( std::size_t index )
			{
				const auto& statement = statements_[ index ];
				if ( const auto* assign
				    = std::get_if<ir::assign>( &statement.operation ) )
				{
					return classify( assign->value )
					    <= value_class::weak_memory;
				}
				return statement.guard
				    && std::holds_alternative<ir::branch>( statement.operation );
			}

			// Work backwards so chained folds are checked up to their final use.
			void fold()
			{
				for ( auto index = statements_.size(); index-- > 0; )
				{
					const auto& statement = statements_[ index ];
					const auto* assign
					    = std::get_if<ir::assign>( &statement.operation );
					if ( statement.guard || !assign
					    || result_.removed[ index ] )
					{
						continue;
					}
					const auto variable = assign->destination.index;
					const auto kind = classify( assign->value );
					if ( kind > value_class::weak_memory
					    || kernel_.expressions[ assign->value.index ].type
					        != kernel_.variables[ variable ] )
					{
						continue;
					}
					const auto use = single_use( index, variable );
					if ( !use )
					{
						continue;
					}
					const auto where = site( *use, variable );
					if ( !where )
					{
						continue;
					}
					// Nested folds inherit the risk of skipped evaluation.
					const bool lazy = where->lazy
					    || ( result_.removed[ *use ] && lazy_[ *use ] );
					if ( lazy && kind == value_class::weak_memory )
					{
						continue;
					}
					const auto evaluated
					    = result_.removed[ *use ] ? evaluated_[ *use ] : *use;
					const auto operands = inputs( assign->value );
					bool movable = true;
					for ( auto between = index + 1;
					    movable && between < evaluated; ++between )
					{
						for ( const auto written :
						    result_.effects[ between ].writes )
						{
							if ( std::ranges::contains(
							         operands, written ) )
							{
								movable = false;
							}
						}
						if ( kind == value_class::weak_memory
						    && !memory_neutral( between ) )
						{
							movable = false;
						}
					}
					if ( !movable )
					{
						continue;
					}
					if ( where->statement )
					{
						result_.at_statement.push_back(
						    { *use, variable, assign->value } );
						result_.folds.push_back(
						    { index, *use, variable, std::nullopt } );
					}
					else
					{
						result_.at_read[ where->node.index ]
						    = assign->value;
						result_.folds.push_back(
						    { index, *use, variable, where->node } );
					}
					result_.removed[ index ] = true;
					evaluated_[ index ] = evaluated;
					lazy_[ index ] = lazy;
				}
			}

			const ir::kernel& kernel_;
			const std::vector<ir::statement>& statements_;
			fold_plan result_;
			std::vector<std::vector<std::uint32_t>> reads_;
			std::vector<std::uint32_t> variable_reads_;
			std::vector<std::uint32_t> references_;
			std::vector<value_class> classes_;
			std::vector<std::size_t> evaluated_;
			std::vector<bool> lazy_;
		};
	}

	statement_effects effects( const ir::statement& statement )
	{
		statement_effects result;
		std::visit(
		    [ & ]<typename Node>( const Node& operation )
		    {
			    if constexpr ( std::is_same_v<Node, ir::label> )
			    {
			    }
			    else if constexpr ( encoded_operands<Node> )
			    {
				    collect( operation, result );
			    }
			    else
			    {
				    for_each_field( operation, collector{ result } );
			    }
		    },
		    statement.operation );
		return result;
	}

	bool children( const ir::expression& value, std::vector<ir::expression_id>& output )
	{
		if ( std::holds_alternative<ir::variable_read>( value.operation ) )
		{
			return true;
		}
		statement_effects result;
		std::visit( [ & ]( const auto& operation )
		    { for_each_field( operation, collector{ result, true } ); }, value.operation );
		output.insert( output.end(), result.roots.begin(), result.roots.end() );
		return !result.opaque;
	}

	namespace
	{
		std::uint64_t low_mask( ir::width type )
		{
			const auto bits = ir::bit_count( type );
			return bits >= 64 ? ~std::uint64_t{} : ( std::uint64_t{ 1 } << bits ) - 1;
		}
	}

	ir::expression_id unsigned_expressions::forwarded( ir::expression_id id ) const
	{
		while ( const auto* read
		    = std::get_if<ir::variable_read>( &kernel.expressions[ id.index ].operation ) )
		{
			const auto next = at_read[ id.index ] ? at_read[ id.index ]
			                                      : at_variable[ read->variable.index ];
			if ( !next )
			{
				break;
			}
			id = *next;
		}
		return id;
	}

	std::optional<std::uint64_t> unsigned_expressions::literal( ir::expression_id id ) const
	{
		return simplify( forwarded( id ) ).literal;
	}

	unsigned_expressions::result unsigned_expressions::convert(
	    ir::expression_id id, ir::width target ) const
	{
		const auto mask = low_mask( target );
		if ( const auto bits = literal( id ) )
		{
			return { id, *bits & mask };
		}
		// Narrowing keeps only the low bits. A preceding truncation to fewer
		// bits than the target, however, must still clear the high bits.
		for ( ;; )
		{
			const auto& value = kernel.expressions[ forwarded( id ).index ];
			if ( const auto* extend = std::get_if<ir::zero_extend>( &value.operation ) )
			{
				id = extend->value;
			}
			else if ( const auto* truncate
			    = std::get_if<ir::truncate>( &value.operation );
			    truncate && value.type >= target )
			{
				id = truncate->value;
			}
			else if ( const auto* bits
			    = std::get_if<ir::bitwise_and>( &value.operation );
			    bits && value.type > target )
			{
				if ( ( literal( bits->right ).value_or( 0 ) & mask ) == mask )
				{
					id = bits->left;
				}
				else if ( ( literal( bits->left ).value_or( 0 ) & mask ) == mask )
				{
					id = bits->right;
				}
				else
				{
					break;
				}
			}
			else
			{
				break;
			}
		}
		return { id, std::nullopt };
	}

	unsigned_expressions::result unsigned_expressions::simplify( ir::expression_id id ) const
	{
		const auto& value = kernel.expressions[ id.index ];
		const result unchanged{ id, std::nullopt };
		if ( value.type == ir::width::b1 || value.type == ir::width::b128 )
		{
			return unchanged;
		}
		if ( const auto* constant = std::get_if<ir::constant>( &value.operation ) )
		{
			return { id, constant->value & low_mask( value.type ) };
		}
		const auto unary = [ & ]( ir::expression_id operand, auto operation )
		{
			if ( const auto bits = literal( operand ) )
			{
				return result{ id, operation( *bits ) & low_mask( value.type ) };
			}
			return unchanged;
		};
		if ( const auto* op = std::get_if<ir::zero_extend>( &value.operation ) )
		{
			return unary( op->value, std::identity{} );
		}
		if ( const auto* op = std::get_if<ir::sign_extend>( &value.operation ) )
		{
			return unary( op->value,
			    [ & ]( std::uint64_t bits )
			    {
				    const auto mask
				        = low_mask( kernel.expressions[ op->value.index ].type );
				    bits &= mask;
				    return bits > ( mask >> 1 ) ? bits | ~mask : bits;
			    } );
		}
		if ( const auto* op = std::get_if<ir::truncate>( &value.operation ) )
		{
			return unary( op->value, std::identity{} );
		}
		if ( const auto* op = std::get_if<ir::bitwise_not>( &value.operation ) )
		{
			return unary( op->value, std::bit_not{} );
		}
		// Only a literal may disappear. In particular x * 0 and x & 0 must
		// still evaluate x, which may be a forwarded memory access.
		const auto binary = [ & ]<typename Node>( const Node& node, auto operation )
		{
			const auto left = literal( node.left );
			const auto right = literal( node.right );
			if ( left && right )
			{
				return result{
				    id, operation( *left, *right ) & low_mask( value.type ) };
			}
			const auto identity = [ & ]( ir::expression_id other, std::uint64_t bits )
			{
				if constexpr ( std::is_same_v<Node, ir::bitwise_and> )
				{
					auto type = value.type;
					const auto& input
					    = kernel.expressions[ forwarded( other ).index ];
					if ( const auto* extend
					    = std::get_if<ir::zero_extend>( &input.operation ) )
					{
						type = kernel.expressions[ extend->value.index ]
						           .type;
					}
					const auto mask = low_mask( type );
					return ( bits & mask ) == mask;
				}
				return bits == ( std::is_same_v<Node, ir::multiply> ? 1u : 0u );
			};
			if ( right && identity( node.left, *right ) )
			{
				return result{ node.left, std::nullopt };
			}
			if ( !std::is_same_v<Node, ir::subtract> && left
			    && identity( node.right, *left ) )
			{
				return result{ node.right, std::nullopt };
			}
			return unchanged;
		};
		if ( const auto* op = std::get_if<ir::add>( &value.operation ) )
		{
			return binary( *op, std::plus{} );
		}
		if ( const auto* op = std::get_if<ir::subtract>( &value.operation ) )
		{
			return binary( *op, std::minus{} );
		}
		if ( const auto* op = std::get_if<ir::multiply>( &value.operation ) )
		{
			return binary( *op, std::multiplies{} );
		}
		if ( const auto* op = std::get_if<ir::bitwise_and>( &value.operation ) )
		{
			return binary( *op, std::bit_and{} );
		}
		if ( const auto* op = std::get_if<ir::bitwise_or>( &value.operation ) )
		{
			return binary( *op, std::bit_or{} );
		}
		if ( const auto* op = std::get_if<ir::bitwise_xor>( &value.operation ) )
		{
			return binary( *op, std::bit_xor{} );
		}
		const auto shift = [ & ]<typename Node>( const Node& node )
		{
			const auto amount = literal( node.amount );
			if ( !amount || *amount >= ir::bit_count( value.type ) )
			{
				return unchanged;
			}
			if ( const auto bits = literal( node.value ) )
			{
				const auto shifted = std::is_same_v<Node, ir::shift_left>
				    ? *bits << *amount
				    : *bits >> *amount;
				return result{ id, shifted & low_mask( value.type ) };
			}
			return *amount == 0 ? result{ node.value, std::nullopt } : unchanged;
		};
		if ( const auto* op = std::get_if<ir::shift_left>( &value.operation ) )
		{
			return shift( *op );
		}
		if ( const auto* op = std::get_if<ir::shift_right_logical>( &value.operation ) )
		{
			return shift( *op );
		}
		if ( const auto* op = std::get_if<ir::shift_right_arithmetic>( &value.operation );
		    op && literal( op->amount ) == 0 )
		{
			return { op->value, std::nullopt };
		}
		return unchanged;
	}

	std::optional<fold_plan> plan( const ir::kernel& kernel )
	{
		return planner( kernel ).run();
	}

	void unfold( fold_plan& plan, std::size_t index )
	{
		const auto& folded = plan.folds[ index ];
		plan.removed[ folded.definition ] = false;
		if ( folded.read )
		{
			plan.at_read[ folded.read->index ].reset();
		}
		else
		{
			std::erase_if( plan.at_statement,
			    [ & ]( const fold_plan::site& entry )
			    {
				    return entry.statement == folded.use
				        && entry.variable == folded.variable;
			    } );
		}
	}
}
