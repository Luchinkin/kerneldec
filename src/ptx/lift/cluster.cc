#include "families.hh"
#include "memory.hh"

#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

namespace kerneldec::ptx
{
	namespace
	{
		using enum operand_role;

		constexpr auto word = shift_amount;

		// PTX ISA 9.7.10 and 9.7.15: .shared::cluster and .cluster scope need
		// PTX 7.8 and sm_90; barrier.cluster .sem needs 8.0, st.async/red.async 8.1.
		constexpr isa_version cluster_version{ 7, 8 };
		constexpr isa_version semantics_version{ 8, 0 };
		constexpr isa_version async_version{ 8, 1 };
		constexpr isa_version async_release_version{ 8, 7 };
		constexpr isa_version async_wide_version{ 9, 2 };
		constexpr unsigned cluster_target = 90;

		enum class shape : std::uint8_t
		{
			barrier,
			fence,
			map,
			rank,
			conversion,
			space_test,
			load,
			store,
			atomic,
			async_store,
			async_reduce,
		};

		struct rule_key
		{
			shape kind{};
			std::uint8_t space{};
			std::uint8_t order{};
			std::uint8_t scope{};
			std::uint8_t count{};
			std::uint8_t operation{};
			std::uint8_t group{};
			bool flag{};

			bool operator==( const rule_key& ) const = default;
		};

		struct rule_text
		{
			std::array<char, 80> text{};
			std::size_t size{};
		};

		struct rule_entry
		{
			rule_key key;
			rule_text name;
			type_set types;
			std::span<const operand_role> roles;
			isa_version version;
			unsigned target{ cluster_target };
		};

		constexpr rule_text spell( std::initializer_list<std::string_view> parts )
		{
			rule_text result;
			for ( const auto part : parts )
			{
				for ( const char character : part )
				{
					result.text[ result.size++ ] = character;
				}
			}
			return result;
		}

		constexpr unsigned bit_class = class_bit( type_class::bit );
		constexpr unsigned unsigned_class = class_bit( type_class::unsigned_integer );
		constexpr unsigned float_class = class_bit( type_class::floating_point );

		constexpr operand_role map_roles[]{ exact, exact, word };
		constexpr operand_role window_map_roles[]{ exact, word };
		constexpr operand_role rank_roles[]{ word, exact };
		constexpr operand_role window_rank_roles[]{ word };
		constexpr operand_role conversion_roles[]{ address, address };
		constexpr operand_role space_test_roles[]{ predicate, address };
		constexpr operand_role window_load_roles[]{ relaxed_destination };
		constexpr operand_role load_roles[]{ relaxed_destination, address };
		constexpr operand_role window_store_roles[]{ relaxed_source };
		constexpr operand_role store_roles[]{ address, relaxed_source };
		constexpr operand_role atomic_roles[]{ exact, exact };
		constexpr operand_role exchange_roles[]{ exact, exact, exact };
		constexpr operand_role value_roles[]{ exact };

		constexpr std::string_view barrier_names[]{ "barrier.cluster.arrive",
		    "barrier.cluster.arrive.release", "barrier.cluster.arrive.relaxed",
		    "barrier.cluster.wait", "barrier.cluster.wait.acquire" };
		constexpr std::string_view space_names[]{
		    ".shared::cluster", ".global", ".shared", ".shared::cta", "" };
		constexpr std::string_view order_names[]{
		    "", ".weak", ".volatile", ".relaxed", ".acquire", ".release", ".acq_rel" };
		constexpr std::string_view scope_names[]{ "", ".cta", ".cluster", ".gpu", ".sys" };
		constexpr std::string_view cache_names[]{
		    "", ".ca", ".cg", ".cs", ".lu", ".cv", ".wb", ".wt" };
		constexpr std::string_view operation_names[]{ ".and", ".or", ".xor", ".exch",
		    ".cas", ".add", ".inc", ".dec", ".min", ".max" };

		constexpr std::uint8_t index( auto value )
		{
			return static_cast<std::uint8_t>( std::to_underlying( value ) );
		}

		constexpr type_set bitwise_types[]{ { bit_class, 32, 64 } };
		constexpr type_set exchange_types[]{ bitwise_types[ 0 ], { bit_class, 128, 128 } };
		constexpr type_set compare_exchange_types[]{
		    { bit_class, 16, 64 }, { bit_class, 128, 128 } };
		constexpr type_set add_types[]{ { type_sets::integer_classes, 32, 32 },
		    { unsigned_class, 64, 64 }, { float_class, 32, 64 } };
		constexpr type_set counter_types[]{ { unsigned_class, 32, 32 } };
		constexpr type_set extremum_types[]{ { type_sets::integer_classes, 32, 64 } };
		constexpr type_set async_bitwise_types[]{ { bit_class, 32, 32 } };
		constexpr type_set async_add_types[]{
		    { type_sets::integer_classes, 32, 32 }, { unsigned_class, 64, 64 } };
		constexpr type_set async_extremum_types[]{ { type_sets::integer_classes, 32, 32 } };
		// `.add.noftz` groups: .f16/.bf16, .f16x2/.bf16x2 and .f32 (PTX 9.4).
		constexpr type_set no_flush_types[]{
		    { float_class | class_bit( type_class::brain_float ), 16, 16 },
		    { class_bit( type_class::half_pair )
		            | class_bit( type_class::brain_float_pair ),
		        32, 32 },
		    { float_class, 32, 32 } };
		constexpr std::uint8_t no_flush_operation = 10;
		constexpr isa_version unflushed_version{ 9, 4 };

		constexpr std::span<const type_set> atomic_groups(
		    cluster_atomic_operation operation )
		{
			switch ( operation )
			{
			case cluster_atomic_operation::bitwise_and:
			case cluster_atomic_operation::bitwise_or:
			case cluster_atomic_operation::bitwise_xor:
				return bitwise_types;
			case cluster_atomic_operation::exchange:
				return exchange_types;
			case cluster_atomic_operation::compare_exchange:
				return compare_exchange_types;
			case cluster_atomic_operation::add:
				return add_types;
			case cluster_atomic_operation::increment:
			case cluster_atomic_operation::decrement:
				return counter_types;
			case cluster_atomic_operation::minimum:
			case cluster_atomic_operation::maximum:
				return extremum_types;
			}
			std::unreachable();
		}

		constexpr std::span<const type_set> async_groups(
		    cluster_atomic_operation operation )
		{
			switch ( operation )
			{
			case cluster_atomic_operation::bitwise_and:
			case cluster_atomic_operation::bitwise_or:
			case cluster_atomic_operation::bitwise_xor:
				return async_bitwise_types;
			case cluster_atomic_operation::add:
				return async_add_types;
			case cluster_atomic_operation::increment:
			case cluster_atomic_operation::decrement:
				return counter_types;
			case cluster_atomic_operation::minimum:
			case cluster_atomic_operation::maximum:
				return async_extremum_types;
			case cluster_atomic_operation::exchange:
			case cluster_atomic_operation::compare_exchange:
				break;
			}
			return {};
		}

		constexpr type_set access_types( bool floating, std::uint8_t count )
		{
			if ( floating )
			{
				return { float_class, 32, count == 4 ? 32u : 64u };
			}
			return { type_sets::data_classes, 8, count == 4 ? 32u : 64u };
		}

		// Scalar .b128 arrived in PTX 8.3, .sys with .b128 in 8.4.
		constexpr isa_version wide_version( cluster_scope scope )
		{
			return scope == cluster_scope::system ? isa_version{ 8, 4 }
			                                      : isa_version{ 8, 3 };
		}

		template <typename Sink> constexpr void generate( Sink&& sink )
		{
			for ( std::uint8_t operation = 0; operation < 5; ++operation )
			{
				for ( const bool aligned : { false, true } )
				{
					sink( rule_entry{
					    { shape::barrier, 0, operation, 0, 0, 0, 0, aligned },
					    spell( { barrier_names[ operation ],
					        aligned ? ".aligned" : "" } ),
					    {}, {},
					    operation == 0 || operation == 3
					        ? cluster_version
					        : semantics_version } );
				}
			}
			for ( const auto semantics : { fence_semantics::unqualified,
			          fence_semantics::sequentially_consistent,
			          fence_semantics::acquire_release } )
			{
				sink( rule_entry{ { shape::fence, 0, index( semantics ) },
				    spell( { "fence",
				        semantics == fence_semantics::sequentially_consistent
				            ? ".sc"
				            : semantics == fence_semantics::acquire_release
				            ? ".acq_rel"
				            : "",
				        ".cluster" } ),
				    {}, {}, cluster_version } );
			}
			// On sm_120, generic .u32 uses the address's low 32 bits;
			// .shared::cluster.u64 uses a 64-bit window address.
			sink( rule_entry{ { shape::map }, spell( { "mapa" } ),
			    { unsigned_class, 32, 64 }, map_roles, cluster_version } );
			sink( rule_entry{ { shape::map, 0, 0, 0, 0, 0, 0, true },
			    spell( { "mapa.shared::cluster" } ), { unsigned_class, 32, 64 },
			    window_map_roles, cluster_version } );
			sink( rule_entry{ { shape::rank }, spell( { "getctarank" } ),
			    { unsigned_class, 32, 64 }, rank_roles, cluster_version } );
			sink( rule_entry{ { shape::rank, 0, 0, 0, 0, 0, 0, true },
			    spell( { "getctarank.shared::cluster" } ), { unsigned_class, 32, 64 },
			    window_rank_roles, cluster_version } );
			sink( rule_entry{ { shape::conversion },
			    spell( { "cvta.to.shared::cluster" } ), { unsigned_class, 64, 64 },
			    conversion_roles, cluster_version } );
			sink( rule_entry{ { shape::conversion, 0, 0, 0, 0, 0, 0, true },
			    spell( { "cvta.shared::cluster" } ), { unsigned_class, 64, 64 },
			    conversion_roles, cluster_version } );
			sink( rule_entry{ { shape::space_test },
			    spell( { "isspacep.shared::cluster" } ), {}, space_test_roles,
			    cluster_version } );
			for ( const bool store : { false, true } )
			{
				const auto kind = store ? shape::store : shape::load;
				const auto base
				    = store ? std::string_view( "st" ) : std::string_view( "ld" );
				const auto ordered
				    = store ? cluster_order::release : cluster_order::acquire;
				for ( std::uint8_t space = 0; space < 5; ++space )
				{
					const bool window = space != index( cluster_space::global )
					    && space != index( cluster_space::generic );
					const auto scalar_roles = store
					    ? ( window ? std::span<const operand_role>(
					                     window_store_roles )
					               : std::span<const operand_role>(
					                     store_roles ) )
					    : ( window ? std::span<const operand_role>(
					                     window_load_roles )
					               : std::span<const operand_role>(
					                     load_roles ) );
					const auto emit
					    = [ & ]( cluster_order order, cluster_scope scope,
					          std::uint8_t count,
					          cluster_cache cache = cluster_cache::none )
					{
						const auto name
						    = spell( { base, order_names[ index( order ) ],
						        scope_names[ index( scope ) ],
						        space_names[ space ],
						        cache_names[ index( cache ) ],
						        count == 2       ? ".v2"
						            : count == 4 ? ".v4"
						                         : "" } );
						rule_key key{ kind, space, index( order ),
						    index( scope ), count, index( cache ) };
						for ( const bool floating : { false, true } )
						{
							key.group
							    = static_cast<std::uint8_t>( floating );
							sink( rule_entry{ key, name,
							    access_types( floating, count ),
							    count == 1
							        ? scalar_roles
							        : std::span<const operand_role>{},
							    cluster_version } );
						}
						if ( count == 1
						    && space
						        == index( cluster_space::shared_cluster ) )
						{
							key.group = 2;
							sink( rule_entry{ key, name,
							    { bit_class, 128, 128 }, scalar_roles,
							    wide_version( scope ) } );
						}
					};
					if ( space != index( cluster_space::shared_cluster ) )
					{
						emit( cluster_order::relaxed,
						    cluster_scope::cluster, 1 );
						emit( ordered, cluster_scope::cluster, 1 );
						continue;
					}
					constexpr cluster_cache loads[]{ cluster_cache::none,
					    cluster_cache::ca, cluster_cache::cg, cluster_cache::cs,
					    cluster_cache::lu, cluster_cache::cv };
					constexpr cluster_cache stores[]{ cluster_cache::none,
					    cluster_cache::wb, cluster_cache::cg, cluster_cache::cs,
					    cluster_cache::wt };
					const auto caches = store
					    ? std::span<const cluster_cache>( stores )
					    : std::span<const cluster_cache>( loads );
					for ( const std::uint8_t count : { 1, 2, 4 } )
					{
						for ( const auto cache : caches )
						{
							emit( cluster_order::plain,
							    cluster_scope::none, count, cache );
							emit( cluster_order::weak,
							    cluster_scope::none, count, cache );
						}
						emit( cluster_order::volatile_access,
						    cluster_scope::none, count );
						for ( std::uint8_t scope = 1; scope < 5; ++scope )
						{
							const auto extent
							    = static_cast<cluster_scope>( scope );
							emit(
							    cluster_order::relaxed, extent, count );
							emit( ordered, extent, count );
						}
					}
				}
			}
			for ( const bool reduction : { false, true } )
			{
				// Count only register destinations. A discarded atom keeps its
				// mnemonic and ordering, but has no destination to type-check.
				const auto emit_atomic = [ & ]( rule_entry entry )
				{
					if ( !reduction )
					{
						entry.key.count = 1;
						sink( entry );
						entry.key.count = 0;
						entry.roles = entry.roles.subspan( 1 );
					}
					sink( entry );
				};
				const auto orders = reduction
				    ? std::initializer_list<cluster_order>{ cluster_order::plain,
				          cluster_order::relaxed, cluster_order::release }
				    : std::initializer_list<cluster_order>{ cluster_order::plain,
				          cluster_order::relaxed, cluster_order::acquire,
				          cluster_order::release, cluster_order::acquire_release };
				for ( const auto order : orders )
				{
					for ( std::uint8_t scope = 0; scope < 5; ++scope )
					{
						for ( std::uint8_t operation = 0; operation < 10;
						    ++operation )
						{
							const auto kind
							    = static_cast<cluster_atomic_operation>(
							        operation );
							if ( reduction
							    && ( kind
							            == cluster_atomic_operation::
							                exchange
							        || kind
							            == cluster_atomic_operation::
							                compare_exchange ) )
							{
								continue;
							}
							const auto roles = reduction
							    ? std::span<const operand_role>(
							          value_roles )
							    : kind
							        == cluster_atomic_operation::
							            compare_exchange
							    ? std::span<const operand_role>(
							          exchange_roles )
							    : std::span<const operand_role>(
							          atomic_roles );
							const auto groups = atomic_groups( kind );
							for ( std::uint8_t group = 0;
							    group < groups.size(); ++group )
							{
								emit_atomic( rule_entry{
								    { shape::atomic, 0,
								        index( order ), scope, 0,
								        operation, group,
								        reduction },
								    spell( { reduction ? "red"
								                       : "atom",
								        order_names[ index(
								            order ) ],
								        scope_names[ scope ],
								        ".shared::cluster",
								        operation_names
								            [ operation ] } ),
								    groups[ group ], roles,
								    groups[ group ].minimum_bits
								            == 128
								        ? wide_version( static_cast<
								              cluster_scope>(
								              scope ) )
								        : cluster_version } );
							}
						}
						// Rule operation 10 is .add.noftz.
						for ( std::uint8_t group = 0; group < 3; ++group )
						{
							emit_atomic( rule_entry{
							    { shape::atomic, 0, index( order ),
							        scope, 0, no_flush_operation, group,
							        reduction },
							    spell( { reduction ? "red" : "atom",
							        order_names[ index( order ) ],
							        scope_names[ scope ],
							        ".shared::cluster",
							        ".add.noftz" } ),
							    no_flush_types[ group ],
							    reduction
							        ? std::span<const operand_role>(
							              value_roles )
							        : std::span<const operand_role>(
							              atomic_roles ),
							    group == 2 ? unflushed_version
							               : cluster_version } );
						}
					}
				}
			}
			for ( const auto route :
			    { async_route::cluster, async_route::generic_cluster } )
			{
				const auto space
				    = route == async_route::cluster ? ".shared::cluster" : "";
				constexpr auto completion = ".mbarrier::complete_tx::bytes";
				for ( const bool weak : { false, true } )
				{
					for ( const std::uint8_t count : { 1, 2, 4 } )
					{
						const auto name = spell( { "st.async",
						    weak ? ".weak" : "", space, completion,
						    count == 2       ? ".v2"
						        : count == 4 ? ".v4"
						                     : "" } );
						rule_key key{ shape::async_store, index( route ), 0,
						    0, count, 0, 0, weak };
						const auto roles = count == 1
						    ? std::span<const operand_role>( value_roles )
						    : std::span<const operand_role>{};
						for ( const bool floating : { false, true } )
						{
							auto types
							    = access_types( floating, count );
							types.minimum_bits = 32;
							key.group
							    = static_cast<std::uint8_t>( floating );
							sink( rule_entry{ key, name, types, roles,
							    async_version } );
						}
						if ( count == 1 )
						{
							key.group = 2;
							sink( rule_entry{ key, name,
							    { bit_class, 128, 128 }, roles,
							    async_wide_version } );
						}
					}
				}
				for ( std::uint8_t operation = 0; operation < 10; ++operation )
				{
					const auto groups = async_groups(
					    static_cast<cluster_atomic_operation>( operation ) );
					for ( std::uint8_t group = 0; group < groups.size();
					    ++group )
					{
						sink( rule_entry{
						    { shape::async_reduce, index( route ), 0, 0, 0,
						        operation, group },
						    spell( { "red.async.relaxed.cluster", space,
						        completion,
						        operation_names[ operation ] } ),
						    groups[ group ], value_roles, async_version } );
					}
				}
			}
			for ( const auto& [ route, qualifiers ] :
			    { std::pair{ async_route::release_gpu, ".release.gpu" },
			        std::pair{ async_route::release_sys, ".release.sys" },
			        std::pair{ async_route::mmio_release_sys, ".mmio.release.sys" } } )
			{
				for ( const bool global : { false, true } )
				{
					const auto space = global ? ".global" : "";
					for ( const bool floating : { false, true } )
					{
						sink( rule_entry{
						    { shape::async_store, index( route ), global, 0,
						        1, 0,
						        static_cast<std::uint8_t>( floating ) },
						    spell( { "st.async", qualifiers, space } ),
						    access_types( floating, 1 ), value_roles,
						    async_release_version, 100 } );
					}
					sink( rule_entry{
					    { shape::async_reduce, index( route ), global, 0, 0,
					        index( cluster_atomic_operation::add ) },
					    spell( { "red.async", qualifiers, space, ".add" } ),
					    { type_sets::integer_classes, 32, 64 }, value_roles,
					    async_release_version, 100 } );
				}
			}
		}

		// The rules exceed the constexpr step limit. `entries` owns their names.
		const auto entries = []
		{
			std::vector<rule_entry> result;
			generate( [ & ]( const rule_entry& entry ) { result.push_back( entry ); } );
			return result;
		}();

		const auto rules = []
		{
			std::vector<instruction_rule> result;
			result.reserve( entries.size() );
			for ( const auto& entry : entries )
			{
				result.push_back(
				    { std::string_view( entry.name.text.data(), entry.name.size ),
				        entry.types, entry.roles, entry.version, entry.target } );
			}
			return result;
		}();

		const instruction_rule& rule_of( const rule_key& key )
		{
			for ( std::size_t item = 0; item < entries.size(); ++item )
			{
				if ( entries[ item ].key == key )
				{
					return rules[ item ];
				}
			}
			std::unreachable();
		}

		std::uint8_t type_group( scalar_type type )
		{
			return type.kind == type_class::floating_point ? 1 : 0;
		}

		std::uint8_t access_group( const auto& value )
		{
			return value.state_space == cluster_space::shared_cluster
			        && value.count == 1 && value.type.bits == 128
			    ? 2
			    : type_group( value.type );
		}

		std::uint8_t atomic_group( const cluster_atomic& value )
		{
			const auto type = value.type;
			if ( value.no_flush )
			{
				if ( type.kind == type_class::half_pair
				    || type.kind == type_class::brain_float_pair )
				{
					return 1;
				}
				return type.kind == type_class::floating_point && type.bits == 32
				    ? 2
				    : 0;
			}
			if ( value.operation == cluster_atomic_operation::exchange
			    || value.operation == cluster_atomic_operation::compare_exchange )
			{
				return type.bits == 128 ? 1 : 0;
			}
			if ( value.operation != cluster_atomic_operation::add )
			{
				return 0;
			}
			if ( type.kind == type_class::floating_point )
			{
				return 2;
			}
			return type.bits == 64 ? 1 : 0;
		}

		ir::cluster_type type_of( scalar_type type )
		{
			switch ( type.kind )
			{
			case type_class::unsigned_integer:
				return ir::cluster_type::unsigned_integer;
			case type_class::signed_integer:
				return ir::cluster_type::signed_integer;
			case type_class::floating_point:
				return ir::cluster_type::floating_point;
			case type_class::half_pair:
				return ir::cluster_type::half_pair;
			case type_class::brain_float:
				return ir::cluster_type::brain_float;
			case type_class::brain_float_pair:
				return ir::cluster_type::brain_float_pair;
			default:
				return ir::cluster_type::bits;
			}
		}

		ir::cluster_order order_of( cluster_order order )
		{
			return static_cast<ir::cluster_order>( std::to_underlying( order ) );
		}

		ir::cluster_scope scope_of( cluster_scope scope )
		{
			return static_cast<ir::cluster_scope>( std::to_underlying( scope ) );
		}

		ir::cluster_cache cache_of( cluster_cache cache )
		{
			return static_cast<ir::cluster_cache>( std::to_underlying( cache ) );
		}

		ir::cluster_space space_of( cluster_space space )
		{
			return static_cast<ir::cluster_space>( std::to_underlying( space ) );
		}

		memory_space window_of( cluster_space space )
		{
			switch ( space )
			{
			case cluster_space::global:
				return memory_space::global;
			case cluster_space::generic:
				return memory_space::generic;
			default:
				return memory_space::shared;
			}
		}

		// The asm statement names each register with a 16-, 32- or 64-bit constraint.
		check_result check_constraint_register(
		    const lift_context& context, register_id id, source_span span )
		{
			const auto bits = context.register_type( id ).bits;
			if ( bits == 16 || bits == 32 || bits == 64 )
			{
				return {};
			}
			return lift_context::failure(
			    span, "expected a 16-, 32- or 64-bit destination register" );
		}

		// A shared::cluster or shared::cta window address: a register of the instruction
		// type or a .shared variable.
		read_result read_window_source(
		    lift_context& context, const operand& source, scalar_type type )
		{
			if ( const auto* symbol = std::get_if<symbol_id>( &source.value ) )
			{
				if ( context.symbol_space( *symbol ) != memory_space::shared )
				{
					return lift_context::failure(
					    source.span, "expected a .shared variable" );
				}
				return context.read_operand( source, type.bits );
			}
			const auto* reg = std::get_if<register_id>( &source.value );
			if ( !reg )
			{
				return lift_context::failure(
				    source.span, "expected an address register or variable" );
			}
			if ( auto checked
			    = context.check_register( { *reg, source.span }, exact, type );
			    !checked )
			{
				return std::unexpected( std::move( checked.error() ) );
			}
			return context.read_register( *reg );
		}

		read_result read_register_source( lift_context& context, const operand& source )
		{
			const auto* reg = std::get_if<register_id>( &source.value );
			if ( !reg )
			{
				return lift_context::failure(
				    source.span, "expected an address register" );
			}
			return context.read_register( *reg );
		}

		check_result read_async_addresses(
		    lift_context& context, const auto& operation, auto& result )
		{
			const auto space = operation.route == async_route::cluster
			    ? memory_space::shared
			    : operation.global ? memory_space::global
			                       : memory_space::generic;
			const auto read = [ & ]( const address_operand& operand ) -> read_result
			{
				if ( space != memory_space::shared )
				{
					if ( !std::holds_alternative<register_id>( operand.base ) )
					{
						return lift_context::failure( operand.base_span,
						    "expected a 64-bit address register" );
					}
					if ( auto checked = context.check_operand( operand, address,
					         { type_class::unsigned_integer, 64 } );
					    !checked )
					{
						return std::unexpected(
						    std::move( checked.error() ) );
					}
				}
				return read_memory_address( context, operand, space );
			};
			auto destination = read( operation.address );
			if ( !destination )
			{
				return std::unexpected( std::move( destination.error() ) );
			}
			result.address = *destination;
			if ( has_async_barrier( operation.route ) )
			{
				auto barrier = read( operation.barrier );
				if ( !barrier )
				{
					return std::unexpected( std::move( barrier.error() ) );
				}
				result.barrier = *barrier;
			}
			return {};
		}

		check_result check_elements( lift_context& context, const vector_operand& elements,
		    operand_role role, scalar_type type )
		{
			for ( const auto& element : elements.items() )
			{
				if ( !element.id )
				{
					return lift_context::failure(
					    element.span, "unexpected sink operand" );
				}
				if ( auto checked = context.check_register(
				         { *element.id, element.span }, role, type );
				    !checked )
				{
					return checked;
				}
				if ( role == relaxed_destination )
				{
					if ( auto checked = check_constraint_register(
					         context, *element.id, element.span );
					    !checked )
					{
						return checked;
					}
				}
			}
			return {};
		}
	}

	std::span<const instruction_rule> cluster_rules()
	{
		return rules;
	}

	instruction_view describe( const cluster_barrier& value )
	{
		return { &rule_of( { shape::barrier, 0, index( value.operation ), 0, 0, 0, 0,
		             value.aligned } ),
		    {}, 0, {} };
	}

	instruction_view describe( const cluster_fence& value )
	{
		return { &rule_of( { shape::fence, 0, index( value.semantics ) } ), {}, 0, {} };
	}

	instruction_view describe( const map_address& value )
	{
		if ( value.shared_window )
		{
			return { &rule_of( { shape::map, 0, 0, 0, 0, 0, 0, true } ), { value.type },
			    1, { &value.destination, &value.rank } };
		}
		return { &rule_of( { shape::map } ), { value.type }, 1,
		    { &value.destination, &value.source, &value.rank } };
	}

	instruction_view describe( const cluster_rank_query& value )
	{
		if ( value.shared_window )
		{
			return { &rule_of( { shape::rank, 0, 0, 0, 0, 0, 0, true } ),
			    { value.type }, 1, { &value.destination } };
		}
		return { &rule_of( { shape::rank } ), { value.type }, 1,
		    { &value.destination, &value.source } };
	}

	instruction_view describe( const cluster_address_conversion& value )
	{
		return { &rule_of( { shape::conversion, 0, 0, 0, 0, 0, 0, value.to_generic } ),
		    { value.type }, 1, { &value.destination, &value.source } };
	}

	instruction_view describe( const cluster_space_test& value )
	{
		return { &rule_of( { shape::space_test } ), {}, 0,
		    { &value.destination, &value.source } };
	}

	instruction_view describe( const cluster_load& value )
	{
		const auto& rule = rule_of( { shape::load, index( value.state_space ),
		    index( value.order ), index( value.scope ), value.count, index( value.cache ),
		    access_group( value ) } );
		if ( value.count != 1 )
		{
			return { &rule, { value.type }, 1, {} };
		}
		return { &rule, { value.type }, 1, { &value.destination, &value.address } };
	}

	instruction_view describe( const cluster_store& value )
	{
		const auto& rule = rule_of( { shape::store, index( value.state_space ),
		    index( value.order ), index( value.scope ), value.count, index( value.cache ),
		    access_group( value ) } );
		if ( value.count != 1 )
		{
			return { &rule, { value.type }, 1, {} };
		}
		if ( window_of( value.state_space ) == memory_space::shared )
		{
			return { &rule, { value.type }, 1, { &value.source } };
		}
		return { &rule, { value.type }, 1, { &value.address, &value.source } };
	}

	instruction_view describe( const cluster_atomic& value )
	{
		const auto& rule = rule_of( { shape::atomic, 0, index( value.order ),
		    index( value.scope ), value.destination.has_value(),
		    value.no_flush ? no_flush_operation : index( value.operation ),
		    atomic_group( value ), value.reduction } );
		instruction_view view{ &rule, { value.type }, 1, {} };
		std::size_t count = 0;
		if ( value.destination )
		{
			view.operands[ count++ ] = &*value.destination;
		}
		if ( value.compare )
		{
			view.operands[ count++ ] = &*value.compare;
		}
		view.operands[ count ] = &value.value;
		return view;
	}

	instruction_view describe( const async_store& value )
	{
		const std::uint8_t group
		    = has_async_barrier( value.route ) && value.count == 1 && value.type.bits == 128
		    ? 2
		    : type_group( value.type );
		const auto& rule = rule_of( { shape::async_store, index( value.route ),
		    value.global, 0, value.count, 0, group, value.weak } );
		if ( value.count != 1 )
		{
			return { &rule, { value.type }, 1, {} };
		}
		return { &rule, { value.type }, 1, { &value.source } };
	}

	instruction_view describe( const async_reduce& value )
	{
		const auto group = has_async_barrier( value.route )
		        && value.operation == cluster_atomic_operation::add && value.type.bits == 64
		    ? std::uint8_t{ 1 }
		    : std::uint8_t{ 0 };
		return { &rule_of( { shape::async_reduce, index( value.route ), value.global, 0, 0,
		             index( value.operation ), group } ),
		    { value.type }, 1, { &value.value } };
	}

	lower_result lower( lift_context&, const cluster_barrier& operation )
	{
		return ir::cluster_barrier{ static_cast<ir::cluster_barrier_operation>(
		                                std::to_underlying( operation.operation ) ),
		    operation.aligned };
	}

	// PTX ISA 9.7.15.4: an unqualified fence is fence.acq_rel.
	lower_result lower( lift_context&, const cluster_fence& operation )
	{
		return ir::cluster_fence{
		    operation.semantics == fence_semantics::sequentially_consistent };
	}

	lower_result lower( lift_context& context, const map_address& operation )
	{
		auto source = operation.shared_window
		    ? read_window_source( context, operation.source, operation.type )
		    : read_register_source( context, operation.source );
		if ( !source )
		{
			return std::unexpected( std::move( source.error() ) );
		}
		const auto rank = context.read_operand( operation.rank, 32 );
		const auto value = context.append( width_of( operation.type.bits ),
		    ir::cluster_map{ operation.shared_window, *source, rank } );
		return lift_context::assign( operation.destination.id, value );
	}

	lower_result lower( lift_context& context, const cluster_rank_query& operation )
	{
		auto source = operation.shared_window
		    ? read_window_source( context, operation.source, operation.type )
		    : read_register_source( context, operation.source );
		if ( !source )
		{
			return std::unexpected( std::move( source.error() ) );
		}
		const auto value = context.append( ir::width::b32,
		    ir::cluster_rank{
		        operation.shared_window, *source, width_of( operation.type.bits ) } );
		return lift_context::assign( operation.destination.id, value );
	}

	lower_result lower( lift_context& context, const cluster_address_conversion& operation )
	{
		ir::expression_id address;
		if ( const auto* symbol = std::get_if<symbol_id>( &operation.source.value ) )
		{
			if ( context.symbol_space( *symbol ) != memory_space::shared )
			{
				return lift_context::failure(
				    operation.source.span, "expected a .shared variable" );
			}
			address = context.read_operand( operation.source, 64 );
		}
		else
		{
			auto source = read_register_source( context, operation.source );
			if ( !source )
			{
				return std::unexpected( std::move( source.error() ) );
			}
			address = *source;
		}
		const auto value = context.append( ir::width::b64,
		    ir::cluster_address_conversion{ operation.to_generic, address } );
		return lift_context::assign( operation.destination.id, value );
	}

	lower_result lower( lift_context& context, const cluster_space_test& operation )
	{
		const auto value = context.append( ir::width::b1,
		    ir::cluster_space_test{ context.read_register( operation.source.id ) } );
		return lift_context::assign( operation.destination.id, value );
	}

	lower_result lower( lift_context& context, const cluster_load& operation )
	{
		auto address = read_memory_address(
		    context, operation.address, window_of( operation.state_space ) );
		if ( !address )
		{
			return std::unexpected( std::move( address.error() ) );
		}
		if ( operation.state_space != cluster_space::shared_cluster )
		{
			const auto value = context.append( width_of( operation.type.bits ),
			    ir::cluster_ordered_load{ space_of( operation.state_space ),
			        order_of( operation.order ), *address } );
			return context.assign_relaxed(
			    operation.destination.id, value, operation.type );
		}
		ir::cluster_load result{ order_of( operation.order ), scope_of( operation.scope ),
		    cache_of( operation.cache ), type_of( operation.type ),
		    width_of( operation.type.bits ), operation.count, *address, {} };
		if ( operation.count == 1 )
		{
			if ( operation.type.bits != 128 )
			{
				if ( auto checked = check_constraint_register( context,
				         operation.destination.id, operation.destination.span );
				    !checked )
				{
					return std::unexpected( std::move( checked.error() ) );
				}
			}
			result.destinations[ 0 ] = { operation.destination.id.index };
			return result;
		}
		if ( auto checked = check_elements(
		         context, operation.elements, relaxed_destination, operation.type );
		    !checked )
		{
			return std::unexpected( std::move( checked.error() ) );
		}
		for ( std::size_t item = 0; item < operation.count; ++item )
		{
			result.destinations[ item ]
			    = { operation.elements.elements[ item ].id->index };
		}
		return result;
	}

	lower_result lower( lift_context& context, const cluster_store& operation )
	{
		auto address = read_memory_address(
		    context, operation.address, window_of( operation.state_space ) );
		if ( !address )
		{
			return std::unexpected( std::move( address.error() ) );
		}
		ir::cluster_store result{ space_of( operation.state_space ),
		    order_of( operation.order ), scope_of( operation.scope ),
		    cache_of( operation.cache ), type_of( operation.type ),
		    width_of( operation.type.bits ), operation.count, *address, {} };
		if ( operation.count == 1 )
		{
			auto value = context.read_operand( operation.source, operation.type );
			if ( !value )
			{
				return std::unexpected( std::move( value.error() ) );
			}
			result.values[ 0 ] = *value;
			return result;
		}
		if ( auto checked
		    = check_elements( context, operation.elements, relaxed_source, operation.type );
		    !checked )
		{
			return std::unexpected( std::move( checked.error() ) );
		}
		for ( std::size_t item = 0; item < operation.count; ++item )
		{
			result.values[ item ] = context.resize(
			    context.read_register( *operation.elements.elements[ item ].id ),
			    operation.type.bits );
		}
		return result;
	}

	lower_result lower( lift_context& context, const cluster_atomic& operation )
	{
		auto address
		    = read_memory_address( context, operation.address, memory_space::shared );
		if ( !address )
		{
			return std::unexpected( std::move( address.error() ) );
		}
		auto value = operation.compare
		    ? read_cas_replacement( context, operation.value, operation.type )
		    : context.read_operand( operation.value, operation.type );
		if ( !value )
		{
			return std::unexpected( std::move( value.error() ) );
		}
		ir::cluster_atomic result{ order_of( operation.order ), scope_of( operation.scope ),
		    static_cast<ir::cluster_atomic_operation>(
		        std::to_underlying( operation.operation ) ),
		    type_of( operation.type ), width_of( operation.type.bits ), std::nullopt,
		    *address, *value, std::nullopt, operation.no_flush, operation.reduction };
		if ( operation.compare )
		{
			auto compare = context.read_operand( *operation.compare, operation.type );
			if ( !compare )
			{
				return std::unexpected( std::move( compare.error() ) );
			}
			result.compare = *compare;
		}
		if ( operation.destination )
		{
			result.destination = ir::variable_id{ operation.destination->id.index };
		}
		return result;
	}

	lower_result lower( lift_context& context, const async_store& operation )
	{
		// On sm_120 a literal becomes STAS.64, completing only eight of the
		// sixteen bytes charged to the barrier. A .b128 register gives STAS.128.
		if ( operation.type.bits == 128
		    && !std::holds_alternative<register_id>( operation.source.value ) )
		{
			return lift_context::failure( operation.source.span,
			    "st.async.b128 requires a register: a literal completes only 8 bytes" );
		}
		ir::cluster_async_store result{ operation.weak, type_of( operation.type ),
		    width_of( operation.type.bits ), operation.count, {}, {}, {},
		    static_cast<ir::async_route>( index( operation.route ) ), operation.global };
		if ( auto checked = read_async_addresses( context, operation, result ); !checked )
		{
			return std::unexpected( std::move( checked.error() ) );
		}
		if ( operation.count == 1 )
		{
			auto value = context.read_operand( operation.source, operation.type );
			if ( !value )
			{
				return std::unexpected( std::move( value.error() ) );
			}
			result.values[ 0 ] = *value;
			return result;
		}
		if ( auto checked
		    = check_elements( context, operation.elements, exact, operation.type );
		    !checked )
		{
			return std::unexpected( std::move( checked.error() ) );
		}
		for ( std::size_t item = 0; item < operation.count; ++item )
		{
			result.values[ item ]
			    = context.read_register( *operation.elements.elements[ item ].id );
		}
		return result;
	}

	lower_result lower( lift_context& context, const async_reduce& operation )
	{
		ir::cluster_async_reduce result{
		    static_cast<ir::cluster_atomic_operation>( index( operation.operation ) ),
		    type_of( operation.type ), width_of( operation.type.bits ), {}, {}, {},
		    static_cast<ir::async_route>( index( operation.route ) ), operation.global };
		if ( auto checked = read_async_addresses( context, operation, result ); !checked )
		{
			return std::unexpected( std::move( checked.error() ) );
		}
		auto value = context.read_operand( operation.value, operation.type );
		if ( !value )
		{
			return std::unexpected( std::move( value.error() ) );
		}
		result.value = *value;
		return result;
	}
}
