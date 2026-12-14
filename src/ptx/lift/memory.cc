#include "memory.hh"

#include "families.hh"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace kerneldec::ptx
{
	namespace
	{
		using enum operand_role;

		struct access_spelling
		{
			std::string_view before_space;
			std::string_view after_space;
			isa_version version;
			unsigned architecture{};
		};

		// PTX ISA 9.7.10.8 (ld), 9.7.10.9 (ld.global.nc) and 9.7.10.11 (st), in
		// load_access and store_access order.
		constexpr access_spelling load_accesses[]{
		    { "", "", { 1, 0 }, 10 },
		    { ".weak", "", { 6, 0 }, 70 },
		    { "", ".ca", { 2, 0 }, 20 },
		    { "", ".cg", { 2, 0 }, 20 },
		    { "", ".cs", { 2, 0 }, 20 },
		    { "", ".lu", { 2, 0 }, 20 },
		    { "", ".cv", { 2, 0 }, 20 },
		    { "", ".nc", { 3, 1 }, 32 },
		    { "", ".ca.nc", { 3, 1 }, 32 },
		    { "", ".cg.nc", { 3, 1 }, 32 },
		    { "", ".cs.nc", { 3, 1 }, 32 },
		    { ".volatile", "", { 1, 1 }, 10 },
		    { ".relaxed.cta", "", { 6, 0 }, 70 },
		    { ".relaxed.gpu", "", { 6, 0 }, 70 },
		    { ".relaxed.sys", "", { 6, 0 }, 70 },
		    { ".relaxed.cluster", "", { 7, 8 }, 90 },
		    { ".acquire.cta", "", { 6, 0 }, 70 },
		    { ".acquire.gpu", "", { 6, 0 }, 70 },
		    { ".acquire.sys", "", { 6, 0 }, 70 },
		    { ".acquire.cluster", "", { 7, 8 }, 90 },
		};
		constexpr access_spelling store_accesses[]{
		    { "", "", { 1, 0 }, 10 },
		    { ".weak", "", { 6, 0 }, 70 },
		    { "", ".wb", { 2, 0 }, 20 },
		    { "", ".cg", { 2, 0 }, 20 },
		    { "", ".cs", { 2, 0 }, 20 },
		    { "", ".wt", { 2, 0 }, 20 },
		    { ".volatile", "", { 1, 1 }, 10 },
		    { ".relaxed.cta", "", { 6, 0 }, 70 },
		    { ".relaxed.gpu", "", { 6, 0 }, 70 },
		    { ".relaxed.sys", "", { 6, 0 }, 70 },
		    { ".relaxed.cluster", "", { 7, 8 }, 90 },
		    { ".release.cta", "", { 6, 0 }, 70 },
		    { ".release.gpu", "", { 6, 0 }, 70 },
		    { ".release.sys", "", { 6, 0 }, 70 },
		    { ".release.cluster", "", { 7, 8 }, 90 },
		};
		static_assert( std::size( load_accesses )
		    == std::to_underlying( load_access::acquire_cluster ) + 1u );
		static_assert( std::size( store_accesses )
		    == std::to_underlying( store_access::release_cluster ) + 1u );

		struct space_rule
		{
			std::string_view text;
			memory_space space{};
			bool cta_qualifier{};
			isa_version version{ 1, 0 };
			unsigned architecture{ 10 };
		};

		// Generic addressing needs PTX 2.0 and sm_20; `::cta` needs PTX 7.8 and sm_30.
		// Spaces before `generic_index` are the windows named by cvta and isspacep.
		constexpr space_rule spaces[]{
		    { ".global", memory_space::global },
		    { ".shared", memory_space::shared },
		    { ".shared::cta", memory_space::shared, true, { 7, 8 }, 30 },
		    { ".local", memory_space::local },
		    { ".const", memory_space::constant },
		    { "", memory_space::generic, false, { 2, 0 }, 20 },
		};
		constexpr std::size_t space_count = std::size( spaces );
		constexpr std::size_t generic_index = space_count - 1;

		constexpr std::size_t space_index( memory_space space, bool cta_qualifier )
		{
			for ( std::size_t index = 0; index < space_count; ++index )
			{
				if ( spaces[ index ].space == space
				    && spaces[ index ].cta_qualifier == cta_qualifier )
				{
					return index;
				}
			}
			std::unreachable();
		}

		constexpr bool permitted( memory_space space, const access_spelling& access )
		{
			if ( access.after_space.ends_with( ".nc" ) )
			{
				return space == memory_space::global;
			}
			if ( access.before_space == ".volatile" )
			{
				return space != memory_space::constant;
			}
			return access.before_space.empty() || access.before_space == ".weak"
			    || space == memory_space::global || space == memory_space::shared
			    || space == memory_space::generic;
		}

		// Variants are scalar, .v2, .v4 and .v8, each with integer/bit, .f32, .f64 and wide
		// (scalar .b128, 64-bit integer .v4) types.
		constexpr std::size_t type_groups = 4;
		constexpr std::size_t vector_kinds = 4;
		constexpr std::size_t variants = vector_kinds * type_groups;
		constexpr std::string_view vector_suffixes[]{ "", ".v2", ".v4", ".v8" };
		constexpr unsigned vector_counts[]{ 1, 2, 4, 8 };

		constexpr operand_role load_roles[]{ relaxed_destination, address };
		constexpr operand_role window_load_roles[]{ relaxed_destination };
		constexpr operand_role parameter_roles[]{ relaxed_destination, parameter };
		constexpr operand_role store_roles[]{ address, relaxed_source };
		constexpr operand_role window_store_roles[]{ relaxed_source };
		constexpr operand_role parameter_store_roles[]{ parameter, relaxed_source };
		constexpr operand_role vector_roles[]{ address };
		constexpr operand_role vector_parameter_roles[]{ parameter };
		constexpr operand_role address_roles[]{ address, address };
		constexpr operand_role space_test_roles[]{ predicate, address };

		constexpr type_set address_types{
		    class_bit( type_class::unsigned_integer ), 64, 64 };

		// Window-space address operands are checked by read_memory_address instead.
		constexpr std::span<const operand_role> access_roles( bool scalar, bool window,
		    std::span<const operand_role> roles,
		    std::span<const operand_role> window_roles )
		{
			if ( !scalar )
			{
				return window ? std::span<const operand_role>{}
				              : std::span<const operand_role>( vector_roles );
			}
			return window ? window_roles : roles;
		}

		constexpr type_set variant_types( std::size_t vector, std::size_t group )
		{
			const unsigned count = vector_counts[ vector ];
			const auto floating = class_bit( type_class::floating_point );
			switch ( group )
			{
			case 0:
				return count == 8 ? type_set{ type_sets::data_classes, 32, 32 }
				                  : type_set{ type_sets::data_classes, 8,
				                        std::min( 64u, 128u / count ) };
			case 1:
				return { floating, 32, 32 };
			case 2:
				return count <= 4 ? type_set{ floating, 64, 64 } : type_set{};
			default:
				return count == 1
				    ? type_set{ class_bit( type_class::bit ), 128, 128 }
				    : count == 4 ? type_set{ type_sets::data_classes, 64, 64 }
				                 : type_set{};
			}
		}

		// PTX ISA 9.7.10.8, 9.7.10.9 and 9.7.10.11: .v8.b32 and .v4.b64 need PTX 8.8, sm_100
		// and the .global window (or generic addresses of it).
		constexpr bool wide_vector( std::size_t vector, std::size_t group )
		{
			return vector == 3 || ( vector == 2 && group >= 2 );
		}

		// .b128 needs PTX 8.3 and sm_70.
		constexpr bool wide_scalar( std::size_t vector, std::size_t group )
		{
			return vector == 0 && group == 3;
		}

		struct rule_spelling
		{
			char text[ 40 ]{};
			std::size_t size{};

			[[nodiscard]] constexpr std::string_view view() const
			{
				return { text, size };
			}
		};

		struct rule_source
		{
			rule_spelling name;
			type_set types;
			std::span<const operand_role> roles;
			isa_version version{ 1, 0 };
			unsigned architecture{ 10 };
		};

		// Raw pointers keep the constant evaluation within the step limit of checked
		// standard-library iterators.
		constexpr rule_spelling spell( std::initializer_list<std::string_view> parts )
		{
			rule_spelling result;
			for ( const auto part : parts )
			{
				const char* const characters = part.data();
				for ( std::size_t index = 0; index != part.size(); ++index )
				{
					result.text[ result.size++ ] = characters[ index ];
				}
			}
			return result;
		}

		// .f64 accesses require sm_13; .volatile on .local requires PTX 9.1; .sys ordering of
		// .b128 requires PTX 8.4.
		constexpr rule_source memory_rule( std::string_view base, const space_rule& space,
		    const access_spelling& access, std::size_t vector, std::size_t group,
		    type_set types, std::span<const operand_role> roles )
		{
			auto version = std::max( access.version, space.version );
			auto architecture = std::max( access.architecture, space.architecture );
			if ( space.space == memory_space::local
			    && access.before_space == ".volatile" )
			{
				version = std::max( version, isa_version{ 9, 1 } );
			}
			if ( wide_scalar( vector, group ) )
			{
				version = std::max( version,
				    access.before_space.ends_with( ".sys" ) ? isa_version{ 8, 4 }
				                                            : isa_version{ 8, 3 } );
				architecture = std::max( architecture, 70u );
			}
			if ( wide_vector( vector, group ) )
			{
				version = std::max( version, isa_version{ 8, 8 } );
				architecture = std::max( architecture, 100u );
			}
			return { spell( { base, access.before_space, space.text, access.after_space,
			             vector_suffixes[ vector ] } ),
			    types, roles, version,
			    group == 2 ? std::max( architecture, 13u ) : architecture };
		}

		constexpr type_set space_types(
		    memory_space space, std::size_t vector, std::size_t group )
		{
			if ( wide_vector( vector, group ) && space != memory_space::global
			    && space != memory_space::generic )
			{
				return {};
			}
			return variant_types( vector, group );
		}

		// Indexed by parameter_window. Only loads can select ::entry.
		constexpr space_rule parameter_spaces[]{
		    { ".param", memory_space::param },
		    { ".param::func", memory_space::param, false, { 8, 3 }, 20 },
		    { ".param::entry", memory_space::param, false, { 8, 3 } },
		};

		constexpr std::size_t load_offset = 0;
		constexpr std::size_t store_offset
		    = load_offset + space_count * std::size( load_accesses ) * variants;
		constexpr std::size_t conversion_offset
		    = store_offset + space_count * std::size( store_accesses ) * variants;
		constexpr std::size_t parameter_conversion_offset
		    = conversion_offset + 2 * generic_index;
		constexpr std::size_t space_test_offset = parameter_conversion_offset + 2;
		constexpr std::size_t parameter_test_offset = space_test_offset + generic_index;
		constexpr std::size_t entry_offset = parameter_test_offset + 1;

		constexpr std::size_t uniform_offset = entry_offset + 3;
		constexpr std::size_t parameter_load_offset = uniform_offset + 2 * variants;
		constexpr std::size_t parameter_store_offset = parameter_load_offset
		    + std::size( parameter_spaces ) * std::size( load_accesses ) * variants;
		constexpr std::size_t hint_offset = parameter_store_offset
		    + std::size( parameter_spaces ) * std::size( store_accesses ) * variants;
		constexpr access_spelling uniform_access{ "", "", { 2, 0 }, 10 };

		// Hint tiers avoid multiplying every space, order and type by every hint combination.
		enum class requirement : std::uint8_t
		{
			eviction,
			prefetch,
			policy,
			sys_prefetch,
			sys_policy,
			mmio,
			mmio_ordered,
			readonly_proxy,
			unified,
		};

		constexpr access_spelling requirements[]{
		    { "", ".L1::evict_last", { 7, 4 }, 70 },
		    { "", ".L2::64B", { 7, 4 }, 75 },
		    { "", ".L2::cache_hint", { 7, 4 }, 80 },
		    { ".relaxed.sys", ".L2::64B", { 7, 4 }, 75 },
		    { ".relaxed.sys", ".L2::cache_hint", { 7, 4 }, 80 },
		    { ".mmio.relaxed.sys", "", { 8, 2 }, 70 },
		    { ".mmio", "", { 9, 3 }, 75 },
		    { "", ".proxy::readonly", { 9, 4 }, 90 },
		    { "", ".unified", { 8, 0 }, 90 },
		};
		constexpr std::size_t rule_count
		    = hint_offset + 2 * std::size( requirements ) * variants;

		constexpr std::size_t load_index(
		    std::size_t space, std::size_t access, std::size_t variant )
		{
			return load_offset
			    + ( space * std::size( load_accesses ) + access ) * variants + variant;
		}

		constexpr std::size_t store_index(
		    std::size_t space, std::size_t access, std::size_t variant )
		{
			return store_offset
			    + ( space * std::size( store_accesses ) + access ) * variants + variant;
		}

		constexpr auto sources = []
		{
			std::array<rule_source, parameter_load_offset> result{};
			for ( std::size_t vector = 0; vector < vector_kinds; ++vector )
			{
				for ( std::size_t group = 0; group < type_groups; ++group )
				{
					const auto variant = vector * type_groups + group;
					const auto scalar = vector == 0;
					for ( std::size_t space = 0; space < space_count; ++space )
					{
						const auto& spelling = spaces[ space ];
						const bool window = window_space( spelling.space );
						for ( std::size_t access = 0;
						    access < std::size( load_accesses ); ++access )
						{
							const auto& qualifiers
							    = load_accesses[ access ];
							const bool legal = permitted(
							    spelling.space, qualifiers );
							const auto roles = access_roles( scalar,
							    window, load_roles, window_load_roles );
							result[ load_index( space, access,
							    variant ) ] = memory_rule( "ld",
							    spelling, qualifiers, vector, group,
							    legal ? space_types( spelling.space,
							                vector, group )
							          : type_set{},
							    roles );
						}
						for ( std::size_t access = 0;
						    access < std::size( store_accesses ); ++access )
						{
							const auto& qualifiers
							    = store_accesses[ access ];
							const bool legal = spelling.space
							        != memory_space::constant
							    && permitted(
							        spelling.space, qualifiers );
							const auto roles
							    = access_roles( scalar, window,
							        store_roles, window_store_roles );
							result[ store_index( space, access,
							    variant ) ] = memory_rule( "st",
							    spelling, qualifiers, vector, group,
							    legal ? space_types( spelling.space,
							                vector, group )
							          : type_set{},
							    roles );
						}
					}
				}
			}
			// PTX ISA 9.7.10.23 (cvta) and 9.7.10.22 (isspacep): PTX 2.0 and sm_20;
			// the .const forms need PTX 3.1.
			for ( std::size_t space = 0; space < generic_index; ++space )
			{
				const auto& spelling = spaces[ space ];
				auto version = std::max( spelling.version, isa_version{ 2, 0 } );
				if ( spelling.space == memory_space::constant )
				{
					version = isa_version{ 3, 1 };
				}
				const auto architecture = std::max( spelling.architecture, 20u );
				result[ conversion_offset + space ]
				    = { spell( { "cvta.to", spelling.text } ), address_types,
				        address_roles, version, architecture };
				result[ conversion_offset + generic_index + space ]
				    = { spell( { "cvta", spelling.text } ), address_types,
				        address_roles, version, architecture };
				result[ space_test_offset + space ]
				    = { spell( { "isspacep", spelling.text } ), address_types,
				        space_test_roles, version, architecture };
			}
			// The kernel-parameter window: PTX 7.7 and sm_70.
			result[ parameter_conversion_offset ] = { spell( { "cvta.to.param" } ),
			    address_types, address_roles, { 7, 7 }, 70 };
			result[ parameter_conversion_offset + 1 ] = {
			    spell( { "cvta.param" } ), address_types, address_roles, { 7, 7 }, 70 };
			result[ parameter_test_offset ] = { spell( { "isspacep.param" } ),
			    address_types, space_test_roles, { 7, 7 }, 70 };
			// `::entry`: PTX 8.3 and sm_70.
			result[ entry_offset ] = { spell( { "cvta.to.param::entry" } ),
			    address_types, address_roles, { 8, 3 }, 70 };
			result[ entry_offset + 1 ] = { spell( { "cvta.param::entry" } ),
			    address_types, address_roles, { 8, 3 }, 70 };
			result[ entry_offset + 2 ] = { spell( { "isspacep.param::entry" } ),
			    address_types, space_test_roles, { 8, 3 }, 70 };
			for ( std::size_t group = 0; group < type_groups; ++group )
			{
				// ldu vectors span at most 128 bits.
				for ( std::size_t vector = 0; vector < vector_kinds; ++vector )
				{
					const auto variant = vector * type_groups + group;
					const auto roles = access_roles(
					    vector == 0, false, load_roles, window_load_roles );
					const auto types = wide_vector( vector, group )
					    ? type_set{}
					    : variant_types( vector, group );
					result[ uniform_offset + variant ]
					    = memory_rule( "ldu", spaces[ 0 ], uniform_access,
					        vector, group, types, roles );
					result[ uniform_offset + variants + variant ]
					    = memory_rule( "ldu", spaces[ generic_index ],
					        uniform_access, vector, group, types, roles );
				}
			}
			return result;
		}();

		// Evaluate the parameter windows separately to stay within Clang's constexpr
		// step limit. Whether a cache operator is representable depends on the address.
		constexpr auto parameter_sources = []
		{
			std::array<rule_source, hint_offset - parameter_load_offset> result{};
			std::size_t index = 0;
			for ( const bool store : { false, true } )
			{
				const auto accesses = store ? std::size( store_accesses )
				                            : std::size( load_accesses );
				const auto* spellings = store ? store_accesses : load_accesses;
				const auto permitted_count = store
				    ? std::to_underlying( store_access::volatile_access )
				    : std::to_underlying( load_access::non_coherent );
				const std::span<const operand_role> scalar_roles
				    = store ? parameter_store_roles : parameter_roles;
				for ( std::size_t window = 0;
				    window < std::size( parameter_spaces ); ++window )
				{
					const auto& space = parameter_spaces[ window ];
					const bool writable = window
					    != std::to_underlying( parameter_window::entry );
					for ( std::size_t access = 0; access < accesses; ++access )
					{
						// Keep the full spelling even for rejected hand-built operations.
						const bool legal = access < permitted_count
						    && ( !store || writable );
						for ( std::size_t variant = 0; variant < variants;
						    ++variant )
						{
							const auto vector = variant / type_groups;
							const auto group = variant % type_groups;
							const auto types = legal
							    ? space_types(
							          space.space, vector, group )
							    : type_set{};
							result[ index++ ] = memory_rule(
							    store ? "st" : "ld", space,
							    spellings[ access ], vector, group,
							    types,
							    vector == 0 ? scalar_roles
							                : vector_parameter_roles );
						}
					}
				}
			}
			return result;
		}();

		constexpr auto rules = []
		{
			std::array<instruction_rule, rule_count> result{};
			for ( std::size_t index = 0; index < hint_offset; ++index )
			{
				const auto& source = index < parameter_load_offset
				    ? sources[ index ]
				    : parameter_sources[ index - parameter_load_offset ];
				result[ index ] = { source.name.view(), source.types, source.roles,
				    source.version, source.architecture };
			}
			std::size_t index = hint_offset;
			for ( const bool store : { false, true } )
			{
				for ( const auto& gate : requirements )
				{
					for ( std::size_t variant = 0; variant < variants;
					    ++variant )
					{
						const auto vector = variant / type_groups;
						const auto group = variant % type_groups;
						const auto roles = vector != 0
						    ? std::span<const operand_role>( vector_roles )
						    : store
						    ? std::span<const operand_role>( store_roles )
						    : std::span<const operand_role>( load_roles );
						// ptxas 13.5 rejects .b128 with .proxy::readonly.
						const auto types
						    = gate.after_space == ".proxy::readonly"
						        && wide_scalar( vector, group )
						    ? type_set{}
						    : variant_types( vector, group );
						const auto source
						    = memory_rule( store ? "st" : "ld", spaces[ 0 ],
						        gate, vector, group, types, roles );
						result[ index++ ] = { store ? "st" : "ld", types,
						    roles, source.version, source.architecture };
					}
				}
			}
			return result;
		}();

		std::size_t variant_of( std::size_t vector, scalar_type type )
		{
			const std::size_t group = type.kind == type_class::floating_point
			    ? ( type.bits == 64 ? 2 : 1 )
			    : type.bits == 128 || ( vector == 2 && type.bits == 64 ) ? 3
			                                                             : 0;
			return vector * type_groups + group;
		}

		std::size_t vector_of( const vector_operand& elements )
		{
			return elements.count == 8 ? 3 : elements.count == 4 ? 2 : 1;
		}

		template <typename Access>
		const instruction_rule& parameter_rule( Access access, std::size_t vector,
		    scalar_type type, bool load, parameter_window window )
		{
			const auto index = std::to_underlying( access );
			const auto count
			    = load ? std::size( load_accesses ) : std::size( store_accesses );
			return rules[ ( load ? parameter_load_offset : parameter_store_offset )
			    + ( std::to_underlying( window ) * count + index ) * variants
			    + variant_of( vector, type ) ];
		}

		const instruction_rule& load_rule( memory_space space, bool cta_qualifier,
		    load_access access, std::size_t vector, scalar_type type,
		    parameter_window window = parameter_window::implicit )
		{
			if ( space == memory_space::param )
			{
				return parameter_rule( access, vector, type, true, window );
			}
			return rules[ load_index( space_index( space, cta_qualifier ),
			    std::to_underlying( access ), variant_of( vector, type ) ) ];
		}

		const instruction_rule& store_rule( memory_space space, bool cta_qualifier,
		    store_access access, std::size_t vector, scalar_type type,
		    parameter_window window = parameter_window::implicit )
		{
			if ( space == memory_space::param )
			{
				return parameter_rule( access, vector, type, false, window );
			}
			return rules[ store_index( space_index( space, cta_qualifier ),
			    std::to_underlying( access ), variant_of( vector, type ) ) ];
		}

		const instruction_rule& uniform_rule(
		    memory_space space, std::size_t vector, scalar_type type )
		{
			return rules[ uniform_offset
			    + ( space == memory_space::global ? 0 : variants )
			    + variant_of( vector, type ) ];
		}

		template <typename Operation>
		instruction_view with_hints(
		    instruction_view view, const Operation& value, std::size_t vector, bool store )
		{
			const auto& hints = value.hints;
			if ( !hints.any() )
			{
				return view;
			}
			view.memory_base = view.rule;
			view.memory_hints = &hints;
			// An explicit .weak on a cache operator needs the same gates and roles
			// as a .weak access in this space (including window-space registers).
			if ( hints.explicit_weak && !hints.policy && !hints.prefetch_size
			    && !hints.unified )
			{
				view.rule = store ? &store_rule( value.space, value.cta_qualifier,
				                        store_access::weak, vector, value.type,
				                        value.address.window )
				                  : &load_rule( value.space, value.cta_qualifier,
				                        load_access::weak, vector, value.type,
				                        value.address.window );
				return view;
			}
			const auto name = view.rule->mnemonic;
			const bool sys = name.contains( ".sys" );
			const auto tier = hints.unified ? requirement::unified
			    : hints.readonly_proxy      ? requirement::readonly_proxy
			    : hints.mmio
			    ? ( name.contains( ".relaxed" ) ? requirement::mmio
			                                    : requirement::mmio_ordered )
			    : hints.policy || hints.prefetch_size == 256
			    ? ( sys ? requirement::sys_policy : requirement::policy )
			    : hints.prefetch_size
			    ? ( sys ? requirement::sys_prefetch : requirement::prefetch )
			    : requirement::eviction;
			const auto& gate = rules[ hint_offset
			    + ( ( store ? std::size( requirements ) : 0 )
			          + std::to_underlying( tier ) )
			        * variants
			    + variant_of( vector, value.type ) ];
			// A .cluster scope or 256-bit vector already dominates cache-hint
			// requirements. Otherwise the tier includes the scalar .b128/.sys gates.
			if ( gate.version > view.rule->version
			    || gate.architecture > view.rule->architecture )
			{
				view.rule = &gate;
			}
			return view;
		}

		ir::level1_eviction lower_level1( level1_eviction level1 )
		{
			switch ( level1 )
			{
			case level1_eviction::none:
				return ir::level1_eviction::normal;
			case level1_eviction::evict_normal:
				return ir::level1_eviction::evict_normal;
			case level1_eviction::evict_unchanged:
				return ir::level1_eviction::evict_unchanged;
			case level1_eviction::evict_first:
				return ir::level1_eviction::evict_first;
			case level1_eviction::evict_last:
				return ir::level1_eviction::evict_last;
			case level1_eviction::no_allocate:
				return ir::level1_eviction::no_allocate;
			}
			std::unreachable();
		}

		std::expected<ir::cache_hints, diagnostic> lower_hints(
		    lift_context& context, const cache_hints& hints, bool weak, bool cta )
		{
			ir::cache_hints result{ lower_level1( hints.level1 ),
			    static_cast<ir::level2_eviction>( hints.level2 ),
			    weak || hints.explicit_weak, cta, hints.mmio, hints.readonly_proxy,
			    hints.prefetch_size, {}, hints.unified };
			if ( hints.policy )
			{
				constexpr scalar_type policy_type{ type_class::bit, 64 };
				if ( auto checked
				    = context.check_operand( *hints.policy, exact, policy_type );
				    !checked )
				{
					return std::unexpected( std::move( checked.error() ) );
				}
				const auto policy
				    = context.read_operand( *hints.policy, policy_type );
				if ( !policy )
				{
					return std::unexpected( policy.error() );
				}
				result.policy = *policy;
			}
			return result;
		}

		struct lowered_access
		{
			ir::memory_access access{};
			ir::memory_scope scope{};
		};

		lowered_access ordered( ir::memory_access access, unsigned scope )
		{
			return { access, static_cast<ir::memory_scope>( scope ) };
		}

		lowered_access lower_access( load_access access )
		{
			const auto value = std::to_underlying( access );
			switch ( access )
			{
			case load_access::plain:
			case load_access::weak:
				return {};
			case load_access::cache_all:
				return { ir::memory_access::cache_all };
			case load_access::cache_global:
				return { ir::memory_access::cache_global };
			case load_access::cache_streaming:
				return { ir::memory_access::cache_streaming };
			case load_access::last_use:
				return { ir::memory_access::last_use };
			case load_access::cache_volatile:
				return { ir::memory_access::cache_volatile };
			case load_access::non_coherent:
				return { ir::memory_access::non_coherent };
			case load_access::cache_all_non_coherent:
				return { ir::memory_access::cache_all_non_coherent };
			case load_access::cache_global_non_coherent:
				return { ir::memory_access::cache_global_non_coherent };
			case load_access::cache_streaming_non_coherent:
				return { ir::memory_access::cache_streaming_non_coherent };
			case load_access::volatile_access:
				return { ir::memory_access::volatile_access };
			case load_access::relaxed_cta:
			case load_access::relaxed_gpu:
			case load_access::relaxed_sys:
			case load_access::relaxed_cluster:
				return ordered( ir::memory_access::relaxed,
				    value - std::to_underlying( load_access::relaxed_cta ) );
			case load_access::acquire_cta:
			case load_access::acquire_gpu:
			case load_access::acquire_sys:
			case load_access::acquire_cluster:
				return ordered( ir::memory_access::acquire,
				    value - std::to_underlying( load_access::acquire_cta ) );
			}
			std::unreachable();
		}

		lowered_access lower_access( store_access access )
		{
			const auto value = std::to_underlying( access );
			switch ( access )
			{
			case store_access::plain:
			case store_access::weak:
				return {};
			case store_access::write_back:
				return { ir::memory_access::write_back };
			case store_access::cache_global:
				return { ir::memory_access::cache_global };
			case store_access::cache_streaming:
				return { ir::memory_access::cache_streaming };
			case store_access::write_through:
				return { ir::memory_access::write_through };
			case store_access::volatile_access:
				return { ir::memory_access::volatile_access };
			case store_access::relaxed_cta:
			case store_access::relaxed_gpu:
			case store_access::relaxed_sys:
			case store_access::relaxed_cluster:
				return ordered( ir::memory_access::relaxed,
				    value - std::to_underlying( store_access::relaxed_cta ) );
			case store_access::release_cta:
			case store_access::release_gpu:
			case store_access::release_sys:
			case store_access::release_cluster:
				return ordered( ir::memory_access::release,
				    value - std::to_underlying( store_access::release_cta ) );
			}
			std::unreachable();
		}

		// Register lanes have one size. Only 256-bit transactions skip memory lanes.
		std::expected<std::uint8_t, diagnostic> check_elements( const lift_context& context,
		    const vector_operand& elements, operand_role role, scalar_type type,
		    std::uint8_t literals = 0 )
		{
			if ( elements.count != 2 && elements.count != 4 && elements.count != 8 )
			{
				return lift_context::failure(
				    elements.span, "expected 2, 4 or 8 vector elements" );
			}
			unsigned width = 0;
			std::uint8_t sinks = 0;
			for ( unsigned index = 0; index < elements.count; ++index )
			{
				const auto& element = elements.elements[ index ];
				const auto bit = static_cast<std::uint8_t>( 1u << index );
				if ( literals & bit )
				{
					if ( role == exact )
					{
						return lift_context::failure( element.span,
						    "L2 eviction requires register operands" );
					}
					continue;
				}
				if ( element.sink() )
				{
					if ( elements.count * type.bits != 256 )
					{
						return lift_context::failure( element.span,
						    "sink symbol '_' is not allowed here" );
					}
					sinks |= bit;
					continue;
				}
				if ( auto checked = context.check_register(
				         { *element.id, element.span }, role, type );
				    !checked )
				{
					return std::unexpected( std::move( checked.error() ) );
				}
				const unsigned bits = context.register_type( *element.id ).bits;
				if ( width != 0 && bits != width )
				{
					return lift_context::failure( element.span,
					    "vector elements must have the same size" );
				}
				width = bits;
			}
			if ( std::popcount( sinks ) == elements.count )
			{
				return lift_context::failure( elements.span,
				    "memory vector cannot consist entirely of sinks" );
			}
			return sinks;
		}

		check_result check_variable_space(
		    const variable_declaration& variable, memory_space space, source_span span )
		{
			if ( variable.space == space )
			{
				return {};
			}
			return lift_context::failure( span,
			    "variable is not in the " + std::string( space_spelling( space ) )
			        + " state space" );
		}

		// PTX ISA 9.7.10.8: the whole vector lies within the parameter.
		check_result check_parameter_vector( const lift_context& context,
		    const address_operand& address, std::size_t count, unsigned bits )
		{
			return context.check_parameter_range( address, count * bits / 8 );
		}

		ir::memory_type memory_type_of( scalar_type type )
		{
			switch ( type.kind )
			{
			case type_class::unsigned_integer:
				return ir::memory_type::unsigned_integer;
			case type_class::signed_integer:
				return ir::memory_type::signed_integer;
			case type_class::floating_point:
				return ir::memory_type::floating_point;
			default:
				return ir::memory_type::bits;
			}
		}

		constexpr bool non_coherent_cache( load_access access )
		{
			return access == load_access::cache_all_non_coherent
			    || access == load_access::cache_global_non_coherent
			    || access == load_access::cache_streaming_non_coherent;
		}

		// Scalar libcu++ overloads cover .global weak/.nc with these priorities
		// and a 256B prefetch. Other hinted accesses need the typed assembly path.
		template <typename Operation> bool assembly_scalar( const Operation& operation )
		{
			const auto& hints = operation.hints;
			const auto access = operation.access;
			using access_type = decltype( operation.access );
			const bool ordinary
			    = access == access_type::plain || access == access_type::weak;
			bool nc = false;
			if constexpr ( requires { access_type::non_coherent; } )
			{
				nc = access == access_type::non_coherent;
				if ( non_coherent_cache( access ) )
				{
					return true;
				}
			}
			if ( !hints.any() )
			{
				return operation.space != memory_space::global && !ordinary
				    && access < access_type::volatile_access;
			}
			return operation.space != memory_space::global || ( !ordinary && !nc )
			    || access == access_type::weak || hints.unified || hints.readonly_proxy
			    || hints.level1 == level1_eviction::evict_unchanged
			    || hints.level1 == level1_eviction::evict_normal
			    || ( hints.prefetch_size != 0 && hints.prefetch_size != 256 );
		}

		template <typename Load> check_result check_used_bytes( const Load& operation )
		{
			if ( operation.hints.used_bytes_mask
			    && operation.space != memory_space::global
			    && operation.space != memory_space::generic )
			{
				return lift_context::failure( operation.address.span,
				    "used_bytes_mask requires a global or generic load" );
			}
			return {};
		}

		// Registers are compacted in physical lane order. Skipped lanes contribute
		// to the width of the access but produce no value.
		lower_result lower_elements( lift_context& context, memory_space space,
		    load_access access, scalar_type type, const cache_hints& hints,
		    const address_operand& operand, std::span<const register_id> registers,
		    bool cta, std::uint8_t sinks = 0 )
		{
			const auto address = space == memory_space::param
			    ? read_result{ context.read_address( operand ) }
			    : read_memory_address( context, operand, space, hints.unified );
			if ( !address )
			{
				return std::unexpected( address.error() );
			}
			auto lowered_hints
			    = lower_hints( context, hints, access == load_access::weak, cta );
			if ( !lowered_hints )
			{
				return std::unexpected( lowered_hints.error() );
			}
			lowered_hints->entry_qualifier = operand.window == parameter_window::entry;
			lowered_hints->used_bytes_mask = hints.used_bytes_mask;
			const auto [ lowered, scope ] = lower_access( access );
			ir::vector_load result{ lower_space( space ), lowered, scope,
			    memory_type_of( type ), width_of( type.bits ),
			    static_cast<std::uint8_t>(
			        std::ssize( registers ) + std::popcount( sinks ) ),
			    *address, *lowered_hints };
			result.sinks = sinks;
			// 8-bit elements of asm-spelled loads arrive in 16-bit operands, which the
			// instruction already extends per its type.
			const unsigned element_bits = type.bits == 8
			        && ( space == memory_space::param || non_coherent_cache( access )
			            || hints.any() || hints.used_bytes_mask
			            || access >= load_access::volatile_access
			            || ( space != memory_space::global
			                && access > load_access::weak ) )
			    ? 16
			    : type.bits;
			for ( std::size_t index = 0; index < registers.size(); ++index )
			{
				const auto id = registers[ index ];
				auto value = context.append( width_of( element_bits ),
				    ir::vector_element{ static_cast<std::uint8_t>( index ) } );
				if ( type.bits != 128 )
				{
					value = context.resize( value,
					    context.register_type( id ).bits, is_signed( type ) );
				}
				result.destinations[ index ] = { id.index };
				result.values[ index ] = value;
			}
			return result;
		}

		std::unexpected<diagnostic> unsupported_parameter_cache(
		    const address_operand& address )
		{
			return lift_context::failure( address.base_span,
			    "cache operators on by-value call parameters are unsupported" );
		}

		bool caller_slot( const lift_context& context, symbol_id id )
		{
			const auto& scope = context.scope();
			if ( id.index < scope.module_variables )
			{
				return false;
			}
			const auto index = id.index - scope.module_variables;
			// A .param return is the first local variable. Multiple returns must
			// all be registers (checked by entry_lifter).
			if ( index == 0 && !scope.results.empty() && !scope.results.front().reg )
			{
				return false;
			}
			const auto& slot = scope.variables[ index ];
			return slot.space == memory_space::param && !slot.vector && !slot.unsized;
		}

		// Check the declared ABI: a .reg or flattened byte array can have the same IR width.
		template <typename Signature> bool staging_signature( const Signature& signature )
		{
			// Staging needs a fixed slot per actual, even when an omitted
			// trailing array's inferred bound would fit a native slot.
			return ( signature.parameters.empty()
			           || !signature.parameters.back().variadic )
			    && signature.results.size() <= 1
			    && std::ranges::all_of( signature.results, native_call_parameter )
			    && std::ranges::all_of( signature.parameters, native_call_parameter );
		}

		ir::call_slot staging_slot( const parameter_declaration& formal )
		{
			return { static_cast<std::uint32_t>( parameter_bytes( formal ) ),
			    formal.alignment, formal.flattened, {} };
		}

		bool prepare_staging(
		    const lift_context& context, const call& site, ir::call_staging& staging )
		{
			const auto prepare = [ & ]( const auto& signature )
			{
				if ( !staging_signature( signature ) )
				{
					return false;
				}
				staging.uniform = site.uniform;
				staging.arguments.reserve( signature.parameters.size() );
				for ( const auto& formal : signature.parameters )
				{
					staging.arguments.push_back( staging_slot( formal ) );
				}
				if ( !signature.results.empty() )
				{
					staging.result = staging_slot( signature.results.front() );
				}
				return true;
			};
			const auto& entries = context.program().entries;
			if ( const auto* id = std::get_if<function_id>( &site.callee.value ) )
			{
				return prepare( entries[ id->index ] );
			}
			const auto& reference = *site.signature;
			if ( reference.kind == call_signature_kind::prototype )
			{
				return prepare( context.scope().prototypes[ reference.index ] );
			}
			const auto& targets
			    = context.scope().call_targets[ reference.index ].functions;
			for ( std::size_t i = 1; i < targets.size(); ++i )
			{
				if ( !staging_signature( entries[ targets[ i ].index ] ) )
				{
					return false;
				}
			}
			return prepare( entries[ targets.front().index ] );
		}

		template <typename Operation>
		const Operation* slot_access( const instruction_operation& op )
		{
			const auto* access = std::get_if<Operation>( &op );
			return access && access->space == memory_space::param
			        && std::holds_alternative<symbol_id>( access->address.base )
			    ? access
			    : nullptr;
		}

		bool slot_store( const instruction_operation& op )
		{
			return slot_access<store>( op ) || slot_access<vector_store>( op );
		}

		bool slot_load( const instruction_operation& op )
		{
			return slot_access<load>( op ) || slot_access<vector_load>( op );
		}

		bool matches_slot(
		    const lift_context& context, symbol_id id, const ir::call_slot& slot )
		{
			if ( !caller_slot( context, id ) )
			{
				return false;
			}
			const auto& variable = context.symbol_declaration( id );
			return variable.array == slot.array && variable.alignment == slot.alignment
			    && context.symbol_bytes( id ) == slot.size_bytes;
		}

		// The map contains only arguments during the store group, then only
		// the return symbol during the load group.
		bool bind_transfers( std::span<const instruction> group,
		    std::span<ir::call_slot*> slots, std::uint32_t base )
		{
			const auto bind = [ & ]( const auto& operation, std::uint8_t count = 1 )
			{
				const auto& address = operation.address;
				const auto id = std::get<symbol_id>( address.base );
				auto* slot = id.index < base ? nullptr : slots[ id.index - base ];
				if ( !slot || address.element )
				{
					return false;
				}
				slot->transfers.push_back( { width_of( operation.type.bits ),
				    memory_type_of( operation.type ),
				    lower_access( operation.access ).access,
				    operation.hints.explicit_weak
				        || operation.access == decltype( operation.access )::weak,
				    address.window == parameter_window::function,
				    static_cast<std::uint32_t>( address.offset ), count } );
				return true;
			};
			return std::ranges::all_of( group,
			    [ & ]( const instruction& input )
			    {
				    const auto& op = input.operation;
				    if ( const auto* write = std::get_if<store>( &op ) )
				    {
					    return bind( *write );
				    }
				    if ( const auto* read = std::get_if<load>( &op ) )
				    {
					    return bind( *read );
				    }
				    if ( const auto* write = std::get_if<vector_store>( &op ) )
				    {
					    return bind( *write, write->source.lanes.count );
				    }
				    const auto& read = std::get<vector_load>( op );
				    return bind( read, read.destination.count );
			    } );
		}

		bool complete_slot( ir::call_slot& slot )
		{
			std::ranges::sort( slot.transfers, {}, &ir::call_transfer::offset );
			std::uint64_t offset = 0;
			for ( const auto& piece : slot.transfers )
			{
				const auto bytes = ir::bit_count( piece.bits ) * piece.count / 8;
				if ( offset != piece.offset || offset % bytes != 0
				    || slot.alignment < bytes )
				{
					return false;
				}
				offset += bytes;
			}
			return offset == slot.size_bytes;
		}

		// Scalars without an explicit access use a whole-slot transfer. An
		// aggregate without reads is valid only when the result is discarded.
		bool implicit_transfer( ir::call_slot& slot, bool discarded = false )
		{
			if ( slot.array )
			{
				return discarded;
			}
			slot.transfers.push_back( { width_of( slot.size_bytes * 8 ) } );
			return true;
		}

		// Stores may arrive out of signature order, but no slot can serve two operands.
		bool bind_staging( const lift_context& context, const call& site,
		    std::span<const instruction> stores, std::span<const instruction> loads,
		    std::span<ir::call_slot*> slots, ir::statement_operation& lowered )
		{
			ir::call_staging staging;
			if ( !prepare_staging( context, site, staging ) )
			{
				return false;
			}
			const auto base = context.scope().module_variables;
			const auto* output = site.results.empty()
			    ? nullptr
			    : std::get_if<symbol_id>( &site.results.front().value );
			if ( output && !matches_slot( context, *output, *staging.result ) )
			{
				return false;
			}
			for ( std::size_t i = 0; i < site.arguments.size(); ++i )
			{
				auto& slot = staging.arguments[ i ];
				const auto* id
				    = std::get_if<symbol_id>( &site.arguments[ i ].value );
				if ( !id )
				{
					if ( !implicit_transfer( slot ) )
					{
						return false;
					}
					continue;
				}
				if ( !matches_slot( context, *id, slot )
				    || ( output && output->index == id->index )
				    || slots[ id->index - base ] )
				{
					return false;
				}
				slots[ id->index - base ] = &slot;
			}
			if ( !bind_transfers( stores, slots, base ) )
			{
				return false;
			}
			for ( const auto& value : site.arguments )
			{
				if ( const auto* id = std::get_if<symbol_id>( &value.value ) )
				{
					auto* slot
					    = std::exchange( slots[ id->index - base ], nullptr );
					if ( !complete_slot( *slot ) )
					{
						return false;
					}
				}
			}
			if ( loads.empty() )
			{
				if ( staging.result
				    && !implicit_transfer( *staging.result, site.results.empty() ) )
				{
					return false;
				}
			}
			else
			{
				if ( !output )
				{
					return false;
				}
				auto& result = slots[ output->index - base ];
				result = &*staging.result;
				if ( !bind_transfers( loads, slots, base )
				    || !complete_slot( *result ) )
				{
					return false;
				}
				result = nullptr;
			}
			if ( auto* direct = std::get_if<ir::call>( &lowered ) )
			{
				direct->staging = std::move( staging );
			}
			else
			{
				std::get<ir::indirect_call>( lowered ).staging
				    = std::move( staging );
			}
			return true;
		}

		// After check_parameter_range, a register can only address the entry window.
		// In a kernel, local call slots are symbols, not input parameters (ISA 5.1.6).
		template <typename Operation>
		lower_result lower_parameter_load( lift_context& context,
		    const Operation& operation, std::span<const register_id> registers )
		{
			const auto& address = operation.address;
			const auto type = operation.type;
			const bool entry = std::holds_alternative<register_id>( address.base )
			    || ( context.scope().kind == entry_kind::kernel
			        && std::holds_alternative<parameter_id>( address.base ) );
			if ( entry
			    && ( operation.access != load_access::plain || type.bits == 128 ) )
			{
				if ( context.parameter_copies() )
				{
					return lift_context::failure( address.base_span,
					    "inline PTX kernel parameter loads require sm_70 or "
					    "newer" );
				}
				return lower_elements( context, operation.space, operation.access,
				    type, operation.hints, address, registers, false );
			}
			if ( operation.access > load_access::weak )
			{
				if ( type.bits == 128 )
				{
					return unsupported_parameter_cache( address );
				}
				if ( auto checked = context.defer_call_cache( address ); !checked )
				{
					return std::unexpected( std::move( checked.error() ) );
				}
			}
			// On sm_120 (CUDA 13.5.1 JIT), both formal and return-slot .b128
			// loads lost the upper half regardless of the store width. A .v2.b64
			// load preserved both halves, even after a .b128 store.
			if ( type.bits == 128 )
			{
				return lift_context::failure( address.base_span,
				    "128-bit loads from by-value call parameters lose the upper "
				    "half on sm_120" );
			}
			if ( registers.size() == 1 )
			{
				const auto value = context.read_parameter( address, 0, type.bits );
				return context.assign_relaxed( registers.front(), value, type );
			}
			ir::assign_elements result{ static_cast<std::uint8_t>( registers.size() ) };
			for ( std::size_t index = 0; index < registers.size(); ++index )
			{
				const auto id = registers[ index ];
				result.destinations[ index ] = { id.index };
				result.values[ index ] = context.resize(
				    context.read_parameter( address,
				        static_cast<std::int64_t>( index * type.bits / 8 ),
				        type.bits ),
				    context.register_type( id ).bits, is_signed( type ) );
			}
			return result;
		}
	}

	const address_operand* cached_call_access( const instruction_operation& op )
	{
		if ( const auto* write = slot_access<store>( op );
		    write && write->access > store_access::weak )
		{
			return &write->address;
		}
		if ( const auto* write = slot_access<vector_store>( op );
		    write && write->access > store_access::weak )
		{
			return &write->address;
		}
		if ( const auto* read = slot_access<load>( op );
		    read && read->access > load_access::weak )
		{
			return &read->address;
		}
		const auto* read = slot_access<vector_load>( op );
		return read && read->access > load_access::weak ? &read->address : nullptr;
	}

	check_result lift_context::defer_call_cache( const address_operand& address )
	{
		const auto* id = std::get_if<symbol_id>( &address.base );
		if ( !id || !caller_slot( *this, *id ) || address.element )
		{
			return unsupported_parameter_cache( address );
		}
		cached_call_slots_ = true;
		return {};
	}

	check_result lift_context::attach_call_staging( std::span<ir::statement> body ) const
	{
		if ( !cached_call_slots_ )
		{
			return {};
		}
		// Split at labels so no branch can enter a partially staged sequence.
		std::vector<ir::call_slot*> slots( input_.variables.size() );
		std::span<const instruction> input( input_.instructions );
		while ( !body.empty() )
		{
			const auto end = std::ranges::find_if( body, []( const ir::statement& item )
			    { return std::holds_alternative<ir::label>( item.operation ); } );
			const auto count = static_cast<std::size_t>( end - body.begin() );
			const auto block = input.first( count );
			for ( std::size_t index = 0; index < count; ++index )
			{
				const auto* cached = cached_call_access( block[ index ].operation );
				if ( !cached )
				{
					continue;
				}
				auto site = index;
				if ( slot_load( block[ index ].operation ) )
				{
					while ( site && slot_load( block[ site - 1 ].operation ) )
					{
						--site;
					}
					if ( !site )
					{
						return unsupported_parameter_cache( *cached );
					}
					--site;
				}
				else
				{
					while (
					    site < count && slot_store( block[ site ].operation ) )
					{
						++site;
					}
				}
				const auto* target = site < count
				    ? std::get_if<call>( &block[ site ].operation )
				    : nullptr;
				if ( !target )
				{
					return unsupported_parameter_cache( *cached );
				}
				auto first = site;
				while ( first && slot_store( block[ first - 1 ].operation ) )
				{
					--first;
				}
				auto next = site + 1;
				while ( next < count && slot_load( block[ next ].operation ) )
				{
					++next;
				}
				if ( !bind_staging( *this, *target,
				         block.subspan( first, site - first ),
				         block.subspan( site + 1, next - site - 1 ), slots,
				         body[ site ].operation ) )
				{
					return unsupported_parameter_cache( *cached );
				}
				index = next - 1;
			}
			input = input.subspan( count );
			body = body.subspan( count + ( end != body.end() ? 1 : 0 ) );
		}
		return {};
	}

	ir::address_space lower_space( memory_space space )
	{
		switch ( space )
		{
		case memory_space::global:
			return ir::address_space::global;
		case memory_space::shared:
			return ir::address_space::shared;
		case memory_space::local:
			return ir::address_space::local;
		case memory_space::constant:
			return ir::address_space::constant;
		case memory_space::generic:
			return ir::address_space::generic;
		case memory_space::param:
			return ir::address_space::param;
		}
		std::unreachable();
	}

	std::string_view space_spelling( memory_space space )
	{
		switch ( space )
		{
		case memory_space::global:
			return ".global";
		case memory_space::param:
			return ".param";
		case memory_space::shared:
			return ".shared";
		case memory_space::local:
			return ".local";
		case memory_space::constant:
			return ".const";
		case memory_space::generic:
			return "generic";
		}
		std::unreachable();
	}

	read_result read_memory_address( lift_context& context, const address_operand& address,
	    memory_space space, bool unified_load )
	{
		if ( const auto* symbol = std::get_if<symbol_id>( &address.base ) )
		{
			if ( space == memory_space::generic )
			{
				return lift_context::failure( address.base_span,
				    "generic addressing of a variable is not supported" );
			}
			const auto& variable = context.symbol_declaration( *symbol );
			if ( variable.unified.has_value() != unified_load )
			{
				return lift_context::failure( address.base_span,
				    unified_load ? "'.unified' requires an address register or a "
				                   ".unified variable"
				                 : "a read-only .unified variable requires ld with "
				                   "a .unified "
				                   "address qualifier" );
			}
			if ( auto checked
			    = check_variable_space( variable, space, address.base_span );
			    !checked )
			{
				return std::unexpected( std::move( checked.error() ) );
			}
			return context.read_address( address );
		}
		if ( !window_space( space ) )
		{
			return context.read_address( address );
		}
		const auto base = std::get<register_id>( address.base );
		if ( auto checked = context.check_register( { base, address.base_span },
		         relaxed_source, { type_class::unsigned_integer, 32 } );
		    !checked )
		{
			return std::unexpected( std::move( checked.error() ) );
		}
		auto value = context.resize( context.read_register( base ), 64 );
		if ( address.offset != 0 )
		{
			const auto offset
			    = context.constant( 64, static_cast<std::uint64_t>( address.offset ) );
			value = context.append( ir::width::b64, ir::add{ value, offset } );
		}
		return value;
	}

	std::span<const instruction_rule> memory_rules()
	{
		return rules;
	}

	std::string memory_mnemonic( const instruction_view& instruction )
	{
		const auto& hints = *instruction.memory_hints;
		std::string name( instruction.memory_base->mnemonic );
		if ( hints.mmio || hints.explicit_weak )
		{
			name.insert( 2, hints.mmio ? ".mmio" : ".weak" );
		}
		const auto vector = name.find( ".v", name.size() - 3 );
		const auto suffix
		    = vector == std::string::npos ? std::string{} : name.substr( vector );
		name.resize( name.size() - suffix.size() );
		constexpr std::string_view l1[]{ "", ".L1::evict_normal", ".L1::evict_first",
		    ".L1::evict_last", ".L1::no_allocate", ".L1::evict_unchanged" };
		constexpr std::string_view l2[]{
		    "", ".L2::evict_normal", ".L2::evict_first", ".L2::evict_last" };
		name += l1[ std::to_underlying( hints.level1 ) ];
		name += l2[ std::to_underlying( hints.level2 ) ];
		if ( hints.policy )
		{
			name += ".L2::cache_hint";
		}
		if ( hints.prefetch_size )
		{
			name += ".L2::" + std::to_string( hints.prefetch_size ) + "B";
		}
		name += suffix + "." + type_name( instruction.types[ 0 ] );
		if ( hints.readonly_proxy )
		{
			name += ".proxy::readonly";
		}
		return name;
	}

	instruction_view describe( const load& value )
	{
		const auto& rule = value.uniform
		    ? uniform_rule( value.space, 0, value.type )
		    : load_rule( value.space, value.cta_qualifier, value.access, 0, value.type,
		          value.address.window );
		return with_hints(
		    { &rule, { value.type }, 1, { &value.destination, &value.address } }, value, 0,
		    false );
	}

	instruction_view describe( const vector_load& value )
	{
		const auto vector = vector_of( value.destination );
		const auto& rule = value.uniform
		    ? uniform_rule( value.space, vector, value.type )
		    : load_rule( value.space, value.cta_qualifier, value.access, vector, value.type,
		          value.address.window );
		return with_hints(
		    { &rule, { value.type }, 1, { &value.address } }, value, vector, false );
	}

	instruction_view describe( const store& value )
	{
		const auto& rule = store_rule( value.space, value.cta_qualifier, value.access, 0,
		    value.type, value.address.window );
		instruction_view view{
		    &rule, { value.type }, 1, { &value.address, &value.source } };
		if ( window_space( value.space ) )
		{
			view.operands[ 0 ] = &value.source;
		}
		return with_hints( view, value, 0, true );
	}

	instruction_view describe( const vector_store& value )
	{
		const auto vector = vector_of( value.source.lanes );
		const auto& rule = store_rule( value.space, value.cta_qualifier, value.access,
		    vector, value.type, value.address.window );
		return with_hints(
		    { &rule, { value.type }, 1, { &value.address } }, value, vector, true );
	}

	instruction_view describe( const convert_address& value )
	{
		const auto index = value.entry_qualifier
		    ? entry_offset + ( value.to_generic ? 1 : 0 )
		    : value.space == memory_space::param
		    ? parameter_conversion_offset + ( value.to_generic ? 1 : 0 )
		    : conversion_offset + ( value.to_generic ? generic_index : 0 )
		        + space_index( value.space, value.cta_qualifier );
		return {
		    &rules[ index ], { value.type }, 1, { &value.destination, &value.source } };
	}

	instruction_view describe( const space_test& value )
	{
		const auto index = value.entry_qualifier ? entry_offset + 2
		    : value.space == memory_space::param
		    ? parameter_test_offset
		    : space_test_offset + space_index( value.space, value.cta_qualifier );
		return { &rules[ index ], {}, 0, { &value.destination, &value.source } };
	}

	lower_result lower( lift_context& context, const load& operation )
	{
		const std::span registers( &operation.destination.id, 1 );
		if ( auto checked = check_used_bytes( operation ); !checked )
		{
			return std::unexpected( std::move( checked.error() ) );
		}
		if ( operation.space == memory_space::param )
		{
			return lower_parameter_load( context, operation, registers );
		}
		if ( operation.hints.used_bytes_mask || operation.type.bits == 128
		    || assembly_scalar( operation ) )
		{
			return lower_elements( context, operation.space, operation.access,
			    operation.type, operation.hints, operation.address, registers,
			    operation.cta_qualifier );
		}
		const auto address
		    = read_memory_address( context, operation.address, operation.space );
		if ( !address )
		{
			return std::unexpected( address.error() );
		}
		const auto [ access, scope ] = lower_access( operation.access );
		const auto hints = lower_hints( context, operation.hints,
		    operation.access == load_access::weak, operation.cta_qualifier );
		if ( !hints )
		{
			return std::unexpected( hints.error() );
		}
		const auto value = context.append( width_of( operation.type.bits ),
		    ir::load{ lower_space( operation.space ), *address, access, scope, *hints,
		        memory_type_of( operation.type ) } );
		return context.assign_relaxed( operation.destination.id, value, operation.type );
	}

	lower_result lower( lift_context& context, const vector_load& operation )
	{
		if ( auto checked = check_used_bytes( operation ); !checked )
		{
			return std::unexpected( std::move( checked.error() ) );
		}
		const auto& elements = operation.destination;
		// L2 eviction requires register-sized elements (PTX ISA 9.7.10.8/9).
		const auto role
		    = operation.hints.level2 == level2_eviction::none ? relaxed_destination : exact;
		auto sinks = check_elements( context, elements, role, operation.type );
		if ( !sinks )
		{
			return std::unexpected( std::move( sinks.error() ) );
		}
		std::array<register_id, vector_operand::capacity> registers{};
		std::size_t count = 0;
		for ( const auto& element : elements.items() )
		{
			if ( element.id )
			{
				registers[ count++ ] = *element.id;
			}
		}
		const auto destinations = std::span( registers ).first( count );
		if ( operation.space == memory_space::param )
		{
			if ( auto checked = check_parameter_vector(
			         context, operation.address, elements.count, operation.type.bits );
			    !checked )
			{
				return std::unexpected( std::move( checked.error() ) );
			}
			return lower_parameter_load( context, operation, destinations );
		}
		return lower_elements( context, operation.space, operation.access, operation.type,
		    operation.hints, operation.address, destinations, operation.cta_qualifier,
		    *sinks );
	}

	lower_result lower( lift_context& context, const store& operation )
	{
		if ( operation.space == memory_space::param
		    && operation.access > store_access::weak )
		{
			if ( auto checked = context.defer_call_cache( operation.address );
			    !checked )
			{
				return std::unexpected( std::move( checked.error() ) );
			}
		}
		const bool wide = operation.type.bits == 128;
		const auto value = context.read_operand( operation.source, operation.type );
		if ( !value )
		{
			return std::unexpected( value.error() );
		}
		if ( operation.space == memory_space::param )
		{
			return context.store_parameter(
			    operation.address, std::span( &*value, 1 ) );
		}
		const auto address
		    = read_memory_address( context, operation.address, operation.space );
		if ( !address )
		{
			return std::unexpected( address.error() );
		}
		const auto [ access, scope ] = lower_access( operation.access );
		const auto hints = lower_hints( context, operation.hints,
		    operation.access == store_access::weak, operation.cta_qualifier );
		if ( !hints )
		{
			return std::unexpected( hints.error() );
		}
		if ( wide || assembly_scalar( operation ) )
		{
			ir::vector_store result{ lower_space( operation.space ), access, scope,
			    memory_type_of( operation.type ), 1, *address, *hints };
			result.values[ 0 ] = *value;
			return result;
		}
		return ir::store{ lower_space( operation.space ), *address, *value, access, scope,
		    *hints, memory_type_of( operation.type ) };
	}

	lower_result lower( lift_context& context, const vector_store& operation )
	{
		const auto& elements = operation.source.lanes;
		const auto role
		    = operation.hints.level2 == level2_eviction::none ? relaxed_source : exact;
		auto sinks = check_elements(
		    context, elements, role, operation.type, operation.source.literal_mask );
		if ( !sinks )
		{
			return std::unexpected( std::move( sinks.error() ) );
		}
		if ( operation.space == memory_space::param
		    && operation.access > store_access::weak )
		{
			if ( auto checked = context.defer_call_cache( operation.address );
			    !checked )
			{
				return std::unexpected( std::move( checked.error() ) );
			}
		}
		std::array<ir::expression_id, vector_operand::capacity> values{};
		std::size_t count = 0;
		for ( std::size_t index = 0; index < elements.count; ++index )
		{
			const auto& element = elements.elements[ index ];
			if ( element.id )
			{
				values[ count++ ] = context.resize(
				    context.read_register( *element.id ), operation.type.bits );
			}
			else if ( operation.source.literal_mask & ( 1u << index ) )
			{
				auto value = context.read_operand(
				    { operation.source.literals[ index ], element.span },
				    operation.type );
				if ( !value )
				{
					return std::unexpected( std::move( value.error() ) );
				}
				values[ count++ ] = *value;
			}
		}
		if ( operation.space == memory_space::param )
		{
			return context.store_parameter(
			    operation.address, std::span( values ).first( count ) );
		}
		const auto address
		    = read_memory_address( context, operation.address, operation.space );
		if ( !address )
		{
			return std::unexpected( address.error() );
		}
		const auto [ access, scope ] = lower_access( operation.access );
		const auto hints = lower_hints( context, operation.hints,
		    operation.access == store_access::weak, operation.cta_qualifier );
		if ( !hints )
		{
			return std::unexpected( hints.error() );
		}
		return ir::vector_store{ lower_space( operation.space ), access, scope,
		    memory_type_of( operation.type ), elements.count, *address, *hints, values,
		    *sinks };
	}

	lower_result lower( lift_context& context, const convert_address& operation )
	{
		const auto& source = operation.source;
		ir::expression_id address;
		const auto* element = std::get_if<address_operand>( &source.value );
		const auto* symbol = element ? std::get_if<symbol_id>( &element->base )
		                             : std::get_if<symbol_id>( &source.value );
		if ( symbol )
		{
			if ( auto checked
			    = check_variable_space( context.symbol_declaration( *symbol ),
			        operation.space, source.span );
			    !checked )
			{
				return std::unexpected( std::move( checked.error() ) );
			}
			address = context.read_operand( source, 64u );
		}
		else if ( const auto* reg = std::get_if<register_id>( &source.value ) )
		{
			address = context.read_register( *reg );
		}
		else if ( std::holds_alternative<parameter_id>( source.value )
		    && operation.space == memory_space::param )
		{
			address = context.read_operand( source, 64u );
		}
		else
		{
			return lift_context::failure( source.span,
			    operation.space == memory_space::param
			        ? "expected an address register or kernel parameter"
			        : "expected an address register or variable" );
		}
		if ( operation.space == memory_space::param && context.parameter_copies() )
		{
			return lift_context::assign( operation.destination.id, address );
		}
		const auto space = lower_space( operation.space );
		const auto value = operation.to_generic
		    ? context.append( ir::width::b64, ir::space_to_generic{ space, address } )
		    : context.append( ir::width::b64, ir::generic_to_space{ space, address } );
		return lift_context::assign( operation.destination.id, value );
	}

	lower_result lower( lift_context& context, const space_test& operation )
	{
		const auto value = context.append( ir::width::b1,
		    ir::space_test{ lower_space( operation.space ),
		        context.read_register( operation.source.id ) } );
		return lift_context::assign( operation.destination.id, value );
	}
}
