// Recreated from the PTX ISA 9.5 documentation; non-dimension suq queries are not
// executed on hardware (the driver rejects the module).
#include "families.hh"

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <initializer_list>
#include <optional>
#include <span>
#include <string_view>
#include <utility>

namespace kerneldec::ptx
{
	namespace
	{
		using enum operand_role;

		constexpr operand_role handle_roles[]{ address };
		constexpr operand_role query_roles[]{ exact, address };

		constexpr auto unsigned_class = class_bit( type_class::unsigned_integer );
		constexpr auto signed_class = class_bit( type_class::signed_integer );
		constexpr auto bit_class = class_bit( type_class::bit );

		constexpr type_set access_types{ bit_class, 8, 64 };
		constexpr type_set quad_types{ bit_class, 8, 32 };
		constexpr type_set word_types{ bit_class, 32, 32 };
		constexpr type_set query_types{ bit_class, 32, 32 };
		constexpr type_set no_types{};

		constexpr scalar_type s32{ type_class::signed_integer, 32 };
		constexpr scalar_type u32{ type_class::unsigned_integer, 32 };
		constexpr scalar_type b32{ type_class::bit, 32 };

		struct spelling
		{
			char text[ 24 ]{};
			std::size_t size{};

			[[nodiscard]] constexpr std::string_view view() const
			{
				return { text, size };
			}
		};

		constexpr spelling spell( std::initializer_list<std::string_view> parts )
		{
			spelling result;
			for ( const auto part : parts )
			{
				for ( const char character : part )
				{
					result.text[ result.size++ ] = character;
				}
			}
			return result;
		}

		constexpr std::array<std::string_view, 2> access_names{ "suld.b", "sust.b" };
		constexpr std::array<std::string_view, 5> geometry_names{
		    ".1d", ".2d", ".3d", ".a1d", ".a2d" };
		constexpr std::array<std::string_view, 3> vector_names{ "", ".v2", ".v4" };
		// Indexed by 1 + surface_cache for loads and 1 + surface_cache - 3 for stores; 0 is
		// no cache operator.
		constexpr std::array<std::array<std::string_view, 5>, 2> cache_names{ {
		    { "", ".ca", ".cg", ".cs", ".cv" },
		    { "", ".wb", ".cg", ".cs", ".wt" },
		} };
		constexpr std::array<std::string_view, 2> reduce_names{ "sured.b", "sured.p" };
		constexpr std::array<std::string_view, 5> operation_names{
		    ".add", ".min", ".max", ".and", ".or" };

		// PTX ISA 9.7.13.4: indirect access raises the minimum to 3.1 even for
		// the dimensions and channel attributes. The shared txq enum is sparse here.
		struct query_spec
		{
			texture_attribute attribute;
			std::string_view mnemonic;
			isa_version version;
		};
		constexpr std::array<query_spec, 7> queries{ {
		    { texture_attribute::width, "suq.width", { 3, 1 } },
		    { texture_attribute::height, "suq.height", { 3, 1 } },
		    { texture_attribute::depth, "suq.depth", { 3, 1 } },
		    { texture_attribute::channel_data_type, "suq.channel_data_type", { 3, 1 } },
		    { texture_attribute::channel_order, "suq.channel_order", { 3, 1 } },
		    { texture_attribute::array_size, "suq.array_size", { 4, 1 } },
		    { texture_attribute::memory_layout, "suq.memory_layout", { 4, 2 } },
		} };

		constexpr std::size_t access_rule_count = access_names.size()
		    * geometry_names.size() * cache_names[ 0 ].size() * vector_names.size();
		constexpr std::size_t formatted_offset = access_rule_count;
		constexpr std::size_t reduce_offset
		    = formatted_offset + geometry_names.size() * vector_names.size();
		// sured takes the 1d, 2d and 3d geometries; each spelling has a 32- and a 64-bit row.
		constexpr std::size_t reduce_rule_count
		    = reduce_names.size() * operation_names.size() * 3 * 2;
		constexpr std::size_t query_offset = reduce_offset + reduce_rule_count;
		constexpr std::size_t rule_count = query_offset + queries.size();

		constexpr auto spellings = []
		{
			std::array<spelling, query_offset> result{};
			std::size_t index = 0;
			for ( std::size_t access = 0; access < access_names.size(); ++access )
			{
				for ( const auto geometry : geometry_names )
				{
					for ( const auto cache : cache_names[ access ] )
					{
						for ( const auto vector : vector_names )
						{
							result[ index++ ]
							    = spell( { access_names[ access ],
							        geometry, cache, vector } );
						}
					}
				}
			}
			for ( const auto geometry : geometry_names )
			{
				for ( const auto vector : vector_names )
				{
					result[ index++ ] = spell( { "sust.p", geometry, vector } );
				}
			}
			for ( const auto reduce : reduce_names )
			{
				for ( const auto operation : operation_names )
				{
					for ( std::size_t geometry = 0; geometry < 3; ++geometry )
					{
						const auto text = spell( { reduce, operation,
						    geometry_names[ geometry ] } );
						result[ index++ ] = text;
						result[ index++ ] = text;
					}
				}
			}
			return result;
		}();

		// PTX ISA 9.7.13.2-3: sured.p uses bit types even for arithmetic.
		constexpr type_set reduce_types( bool formatted, std::size_t operation, bool wide )
		{
			const bool ordered = operation == 1 || operation == 2;
			if ( formatted )
			{
				return !wide  ? word_types
				    : ordered ? type_set{ bit_class, 64, 64 }
				              : no_types;
			}
			switch ( operation )
			{
			case 0:
				return wide ? type_set{ unsigned_class, 64, 64 }
				            : type_set{ unsigned_class | signed_class, 32, 32 };
			case 1:
			case 2:
				return wide ? type_set{ unsigned_class | signed_class, 64, 64 }
				            : type_set{ unsigned_class | signed_class, 32, 32 };
			default:
				return wide ? no_types : word_types;
			}
		}

		// PTX ISA 9.7.13: indirect (surface object) access needs PTX 3.1 and sm_20; `.v4`
		// accesses carry at most 16 bytes, so they have no `.b64` form (ptxas: "Vector type
		// too large"); 64-bit sured min/max needs PTX 8.1 and sm_50.
		constexpr auto rules = []
		{
			std::array<instruction_rule, rule_count> result{};
			for ( std::size_t index = 0; index < access_rule_count; ++index )
			{
				result[ index ] = { spellings[ index ].view(),
				    index % vector_names.size() == 2 ? quad_types : access_types,
				    handle_roles, { 3, 1 }, 20 };
			}
			for ( std::size_t index = formatted_offset; index < reduce_offset; ++index )
			{
				result[ index ] = { spellings[ index ].view(), word_types,
				    handle_roles, { 3, 1 }, 20 };
			}
			for ( std::size_t index = reduce_offset; index < query_offset; ++index )
			{
				const auto local = index - reduce_offset;
				const bool wide = local % 2 == 1;
				const auto operation = local / 6 % operation_names.size();
				const bool formatted = local / 6 / operation_names.size() == 1;
				const bool ordered = operation == 1 || operation == 2;
				result[ index ] = { spellings[ index ].view(),
				    reduce_types( formatted, operation, wide ), handle_roles,
				    wide && ordered ? isa_version{ 8, 1 } : isa_version{ 3, 1 },
				    wide && ordered ? 50u : 20u };
			}
			for ( std::size_t index = 0; index < queries.size(); ++index )
			{
				const auto& query = queries[ index ];
				result[ query_offset + index ]
				    = { query.mnemonic, query_types, query_roles, query.version, 20,
				        {}, query.attribute > texture_attribute::depth };
			}
			return result;
		}();

		constexpr auto query_rules = []
		{
			std::array<const instruction_rule*,
			    std::to_underlying( texture_attribute::memory_layout ) + 1>
			    result{};
			for ( std::size_t index = 0; index < queries.size(); ++index )
			{
				result[ std::to_underlying( queries[ index ].attribute ) ]
				    = &rules[ query_offset + index ];
			}
			return result;
		}();

		// The coordinates each geometry reads: padding elements are ignored.
		constexpr std::array<std::uint8_t, 5> coordinate_counts{ 1, 2, 3, 2, 3 };

		std::size_t vector_index( std::size_t count )
		{
			return count == 1 ? 0 : count == 2 ? 1 : 2;
		}

		std::size_t cache_index( std::optional<surface_cache> cache )
		{
			constexpr std::array<std::size_t, 6> columns{ 1, 2, 3, 4, 1, 4 };
			return cache ? columns[ std::to_underlying( *cache ) ] : 0;
		}

		std::size_t access_index( bool store, surface_geometry geometry,
		    std::optional<surface_cache> cache, std::size_t count )
		{
			return ( ( ( store ? 1u : 0u ) * geometry_names.size()
			             + static_cast<std::size_t>( geometry ) )
			               * cache_names[ 0 ].size()
			           + cache_index( cache ) )
			    * vector_names.size()
			    + vector_index( count );
		}

		// Array indexes are .u32 and coordinates .s32; padding elements must be 32-bit
		// registers.
		template <typename Access>
		std::expected<ir::expression_id, diagnostic> read_coordinates(
		    lift_context& context, const Access& operation,
		    std::array<ir::expression_id, 3>& coordinates )
		{
			const std::size_t used
			    = coordinate_counts[ static_cast<std::size_t>( operation.geometry ) ];
			const bool array = operation.geometry == surface_geometry::array1d
			    || operation.geometry == surface_geometry::array2d;
			const auto& elements = operation.coordinates;
			for ( std::size_t index = 0; index < elements.count; ++index )
			{
				const auto& element = elements.elements[ index ];
				const auto expected = index >= used ? b32
				    : index == 0 && array           ? u32
				                                    : s32;
				if ( auto checked = context.check_register(
				         { *element.id, element.span }, exact, expected );
				    !checked )
				{
					return std::unexpected( std::move( checked.error() ) );
				}
			}
			for ( std::size_t index = 0; index < used; ++index )
			{
				coordinates[ index ]
				    = context.read_register( *elements.elements[ index ].id );
			}
			return context.read_register( operation.handle.id );
		}

		ir::surface_geometry lower_geometry( surface_geometry geometry )
		{
			return static_cast<ir::surface_geometry>( std::to_underlying( geometry ) );
		}

		ir::surface_clamp lower_clamp( surface_clamp clamp )
		{
			return static_cast<ir::surface_clamp>( std::to_underlying( clamp ) );
		}

		std::optional<ir::surface_cache> lower_cache( std::optional<surface_cache> cache )
		{
			if ( !cache )
			{
				return std::nullopt;
			}
			return static_cast<ir::surface_cache>( std::to_underlying( *cache ) );
		}

		ir::surface_data lower_data( scalar_type type )
		{
			const bool wide = type.bits == 64;
			switch ( type.kind )
			{
			case type_class::unsigned_integer:
				return wide ? ir::surface_data::u64 : ir::surface_data::u32;
			case type_class::signed_integer:
				return wide ? ir::surface_data::s64 : ir::surface_data::s32;
			default:
				return wide ? ir::surface_data::b64 : ir::surface_data::b32;
			}
		}
	}

	std::span<const instruction_rule> surface_rules()
	{
		return rules;
	}

	instruction_view describe( const surface_load& value )
	{
		return {
		    &rules[ access_index( false, value.geometry, value.cache, value.data.count ) ],
		    { value.type }, 1, { &value.handle } };
	}

	instruction_view describe( const surface_store& value )
	{
		if ( value.formatted )
		{
			return {
			    &rules[ formatted_offset
			        + static_cast<std::size_t>( value.geometry ) * vector_names.size()
			        + vector_index( value.data.count ) ],
			    { value.type }, 1, { &value.handle } };
		}
		return {
		    &rules[ access_index( true, value.geometry, value.cache, value.data.count ) ],
		    { value.type }, 1, { &value.handle } };
	}

	instruction_view describe( const surface_reduce& value )
	{
		const std::size_t index = ( ( ( value.formatted ? 1u : 0u ) * operation_names.size()
		                                + std::to_underlying( value.operation ) )
		                                  * 3
		                              + static_cast<std::size_t>( value.geometry ) )
		        * 2
		    + ( value.type.bits == 64 ? 1u : 0u );
		return { &rules[ reduce_offset + index ], { value.type }, 1, { &value.handle } };
	}

	instruction_view describe( const surface_query& value )
	{
		return { query_rules[ std::to_underlying( value.attribute ) ], { value.type }, 1,
		    { &value.destination, &value.handle } };
	}

	// Measured on sm_120: narrow loads zero-extend into wider destination registers.
	lower_result lower( lift_context& context, const surface_load& operation )
	{
		for ( const auto& element : operation.data.items() )
		{
			if ( auto checked = context.check_register( { *element.id, element.span },
			         relaxed_destination, operation.type );
			    !checked )
			{
				return std::unexpected( std::move( checked.error() ) );
			}
		}
		ir::surface_load result{};
		const auto handle = read_coordinates( context, operation, result.coordinates );
		if ( !handle )
		{
			return std::unexpected( handle.error() );
		}
		result.geometry = lower_geometry( operation.geometry );
		result.clamp = lower_clamp( operation.clamp );
		result.cache = lower_cache( operation.cache );
		result.element = width_of( operation.type.bits );
		result.count = operation.data.count;
		result.handle = *handle;
		result.coordinate_count
		    = coordinate_counts[ static_cast<std::size_t>( operation.geometry ) ];
		for ( std::size_t index = 0; index < operation.data.count; ++index )
		{
			result.destinations[ index ]
			    = { operation.data.elements[ index ].id->index };
		}
		return result;
	}

	// Measured on sm_120: wider source registers store their low bits. sust.p converts the
	// 32-bit values to the surface format (integers saturate, `.f16` rounds toward zero).
	lower_result lower( lift_context& context, const surface_store& operation )
	{
		ir::surface_store result{};
		for ( std::size_t index = 0; index < operation.data.count; ++index )
		{
			const auto& element = operation.data.elements[ index ];
			if ( auto checked = context.check_register(
			         { *element.id, element.span }, relaxed_source, operation.type );
			    !checked )
			{
				return std::unexpected( std::move( checked.error() ) );
			}
			result.values[ index ] = context.resize(
			    context.read_register( *element.id ), operation.type.bits );
		}
		const auto handle = read_coordinates( context, operation, result.coordinates );
		if ( !handle )
		{
			return std::unexpected( handle.error() );
		}
		result.formatted = operation.formatted;
		result.geometry = lower_geometry( operation.geometry );
		result.clamp = lower_clamp( operation.clamp );
		result.cache = lower_cache( operation.cache );
		result.count = operation.data.count;
		result.handle = *handle;
		result.coordinate_count
		    = coordinate_counts[ static_cast<std::size_t>( operation.geometry ) ];
		return result;
	}

	// Measured on sm_120: every reduction is atomic per element and `.clamp`/`.zero` act as
	// for sust; sured.p scales x by the `.ctype` size and takes min/max signedness from
	// the surface format (signed for SINT formats, unsigned otherwise).
	lower_result lower( lift_context& context, const surface_reduce& operation )
	{
		if ( auto checked = context.check_register(
		         { operation.value.id, operation.value.span }, exact, operation.type );
		    !checked )
		{
			return std::unexpected( std::move( checked.error() ) );
		}
		ir::surface_reduce result{};
		result.value = context.read_register( operation.value.id );
		const auto handle = read_coordinates( context, operation, result.coordinates );
		if ( !handle )
		{
			return std::unexpected( handle.error() );
		}
		result.formatted = operation.formatted;
		result.operation = static_cast<ir::surface_reduction>(
		    std::to_underlying( operation.operation ) );
		result.type = lower_data( operation.type );
		result.geometry = lower_geometry( operation.geometry );
		result.clamp = lower_clamp( operation.clamp );
		result.handle = *handle;
		result.coordinate_count
		    = coordinate_counts[ static_cast<std::size_t>( operation.geometry ) ];
		return result;
	}

	lower_result lower( lift_context& context, const surface_query& operation )
	{
		const auto value = context.append( ir::width::b32,
		    ir::resource_query{ static_cast<ir::resource_attribute>(
		                            std::to_underlying( operation.attribute ) ),
		        true, std::nullopt, context.read_register( operation.handle.id ) } );
		return lift_context::assign( operation.destination.id, value );
	}
}
