// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires
// multisample textures or indirect .texref handles for non-dimension txq attributes).
#include "families.hh"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <variant>

namespace kerneldec::ptx
{
	namespace
	{
		using enum operand_role;

		constexpr operand_role handle_roles[]{ address };
		constexpr operand_role query_roles[]{ exact, address };
		constexpr operand_role type_test_roles[]{ predicate, address };

		constexpr type_set word_types{ class_bit( type_class::unsigned_integer )
		        | class_bit( type_class::signed_integer )
		        | class_bit( type_class::floating_point ),
		    32, 32 };
		constexpr type_set half_types{ class_bit( type_class::floating_point ), 16, 16 };
		constexpr type_set half_pair_types{ class_bit( type_class::half_pair ), 32, 32 };
		constexpr type_set query_types{ class_bit( type_class::bit ), 32, 32 };

		constexpr scalar_type f32{ type_class::floating_point, 32 };
		constexpr scalar_type f16{ type_class::floating_point, 16 };
		constexpr scalar_type s32{ type_class::signed_integer, 32 };
		constexpr scalar_type u32{ type_class::unsigned_integer, 32 };
		constexpr scalar_type b32{ type_class::bit, 32 };

		struct spelling
		{
			char text[ 32 ]{};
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

		constexpr std::array<std::string_view, 4> lod_names{
		    "", ".base", ".level", ".grad" };
		constexpr std::array<std::string_view, 9> geometry_names{
		    ".1d", ".2d", ".3d", ".a1d", ".a2d", ".cube", ".acube", ".2dms", ".a2dms" };
		constexpr std::array<std::string_view, 4> component_names{ ".r", ".g", ".b", ".a" };
		constexpr std::array<texture_geometry, 4> gather_geometries{ texture_geometry::d2,
		    texture_geometry::array2d, texture_geometry::cube,
		    texture_geometry::array_cube };
		// Result shapes: four 32-bit values, four `.f16` values, two `.f16x2` pairs.
		constexpr std::array<std::string_view, 3> shape_names{ ".v4", ".v4", ".v2" };
		constexpr std::array<std::string_view, 3> dimensions{
		    ".width", ".height", ".depth" };
		constexpr std::array<std::string_view, 10> reference_attributes{
		    ".channel_data_type", ".channel_order", ".normalized_coords", ".array_size",
		    ".num_mipmap_levels", ".num_samples", ".filter_mode", ".addr_mode_0",
		    ".addr_mode_1", ".addr_mode_2" };
		constexpr std::array<std::string_view, 3> opaque_names{
		    ".texref", ".samplerref", ".surfref" };

		// Every fetch spelling has four rows: plain, with a residency predicate, with an
		// offset or depth-compare operand, and with both.
		constexpr std::size_t variants = 4;
		constexpr std::size_t fetch_spellings
		    = lod_names.size() * geometry_names.size() * shape_names.size();
		constexpr std::size_t gather_offset = fetch_spellings * variants;
		constexpr std::size_t query_offset
		    = gather_offset + component_names.size() * gather_geometries.size() * variants;
		constexpr std::size_t level_offset
		    = query_offset + dimensions.size() + reference_attributes.size();
		constexpr std::size_t type_test_offset = level_offset + dimensions.size();
		constexpr std::size_t rule_count = type_test_offset + opaque_names.size();

		constexpr auto spellings = []
		{
			std::array<spelling, rule_count> result{};
			std::size_t index = 0;
			for ( const auto lod : lod_names )
			{
				for ( const auto geometry : geometry_names )
				{
					for ( const auto shape : shape_names )
					{
						const auto text
						    = spell( { "tex", lod, geometry, shape } );
						for ( std::size_t variant = 0; variant < variants;
						    ++variant )
						{
							result[ index++ ] = text;
						}
					}
				}
			}
			for ( const auto component : component_names )
			{
				for ( const auto geometry : gather_geometries )
				{
					const auto text = spell( { "tld4", component,
					    geometry_names[ static_cast<std::size_t>( geometry ) ],
					    ".v4" } );
					for ( std::size_t variant = 0; variant < variants;
					    ++variant )
					{
						result[ index++ ] = text;
					}
				}
			}
			for ( const auto name : dimensions )
			{
				result[ index++ ] = spell( { "txq", name } );
			}
			for ( const auto name : reference_attributes )
			{
				result[ index++ ] = spell( { "txq", name } );
			}
			for ( const auto name : dimensions )
			{
				result[ index++ ] = spell( { "txq.level", name } );
			}
			for ( const auto name : opaque_names )
			{
				result[ index++ ] = spell( { "istypep", name } );
			}
			return result;
		}();

		struct requirement
		{
			isa_version version;
			unsigned architecture{};
		};

		constexpr requirement combine( requirement left, requirement right )
		{
			return { std::max( left.version, right.version ),
			    std::max( left.architecture, right.architecture ) };
		}

		constexpr requirement variant_requirement( requirement base, std::size_t variant )
		{
			if ( variant % 2 == 1 )
			{
				base = combine( base, { { 7, 1 }, 60 } );
			}
			if ( variant / 2 == 1 )
			{
				base = combine( base, { { 4, 3 }, 30 } );
			}
			return base;
		}

		[[nodiscard]] constexpr bool is_multisample( texture_geometry geometry ) noexcept
		{
			return geometry == texture_geometry::multisample2d
			    || geometry == texture_geometry::array_multisample2d;
		}

		// PTX ISA 9.7.12.3-6. Multisample geometries are doc-derived because
		// CUDA has no API to create a multisample texture.
		constexpr auto rules = []
		{
			std::array<instruction_rule, rule_count> result{};
			std::size_t index = 0;
			for ( std::size_t lod = 0; lod < lod_names.size(); ++lod )
			{
				for ( std::size_t geometry = 0; geometry < geometry_names.size();
				    ++geometry )
				{
					const auto kind = static_cast<texture_geometry>( geometry );
					for ( std::size_t shape = 0; shape < shape_names.size();
					    ++shape )
					{
						requirement base{ { 3, 1 }, 20 };
						if ( is_multisample( kind ) )
						{
							base = combine( base, { { 3, 2 }, 30 } );
						}
						if ( lod == 3
						    && ( kind == texture_geometry::cube
						        || kind == texture_geometry::array_cube ) )
						{
							base = combine( base, { { 4, 3 }, 20 } );
						}
						if ( shape != 0 )
						{
							base = combine( base, { { 4, 2 }, 53 } );
						}
						const auto types = shape == 0 ? word_types
						    : shape == 1              ? half_types
						                              : half_pair_types;
						for ( std::size_t variant = 0; variant < variants;
						    ++variant )
						{
							const auto needed
							    = variant_requirement( base, variant );
							result[ index ]
							    = { spellings[ index ].view(), types,
							        handle_roles, needed.version,
							        needed.architecture, {},
							        is_multisample( kind ) };
							++index;
						}
					}
				}
			}
			for ( std::size_t component = 0; component < component_names.size();
			    ++component )
			{
				for ( const auto geometry : gather_geometries )
				{
					const requirement base = geometry == texture_geometry::d2
					    ? requirement{ { 3, 1 }, 20 }
					    : requirement{ { 4, 3 }, 30 };
					for ( std::size_t variant = 0; variant < variants;
					    ++variant )
					{
						const auto needed
						    = variant_requirement( base, variant );
						result[ index ] = { spellings[ index ].view(),
						    word_types, handle_roles, needed.version,
						    needed.architecture };
						++index;
					}
				}
			}
			// PTX ISA 9.7.12.5: only .num_samples raises the indirect-access target
			// to sm_30. Non-dimension queries fault on ordinary CUDA texture objects.
			for ( ; index < type_test_offset; ++index )
			{
				const bool level = index >= level_offset;
				const auto attribute = static_cast<texture_attribute>(
				    index - ( level ? level_offset : query_offset ) );
				const bool count = attribute == texture_attribute::array_size
				    || attribute == texture_attribute::num_mipmap_levels
				    || attribute == texture_attribute::num_samples;
				const isa_version version = level ? isa_version{ 4, 3 }
				    : count                       ? isa_version{ 4, 1 }
				                                  : isa_version{ 3, 1 };
				result[ index ] = { spellings[ index ].view(), query_types,
				    query_roles, version,
				    level || attribute == texture_attribute::num_samples ? 30u
				                                                         : 20u,
				    {}, attribute > texture_attribute::depth };
			}
			for ( std::size_t type = 0; type < opaque_names.size(); ++type )
			{
				result[ index ] = {
				    spellings[ index ].view(), {}, type_test_roles, { 4, 0 }, 30 };
				++index;
			}
			return result;
		}();

		// Used coordinate, gradient and offset elements per geometry; the rest is padding.
		constexpr std::array<std::uint8_t, 9> coordinate_counts{
		    1, 2, 3, 2, 3, 3, 4, 3, 4 };
		constexpr std::array<std::uint8_t, 9> gradient_counts{ 1, 2, 3, 1, 2, 3, 3, 0, 0 };
		constexpr std::array<std::uint8_t, 9> offset_counts{ 1, 2, 3, 1, 2, 0, 0, 2, 2 };

		[[nodiscard]] bool is_array( texture_geometry geometry ) noexcept
		{
			return geometry == texture_geometry::array1d
			    || geometry == texture_geometry::array2d
			    || geometry == texture_geometry::array_cube;
		}

		[[nodiscard]] std::size_t shape_index( const texture_fetch& value ) noexcept
		{
			if ( value.destination.count == 2 )
			{
				return 2;
			}
			return value.type == f16 ? 1 : 0;
		}

		std::size_t fetch_index( const texture_fetch& value )
		{
			const std::size_t variant = ( value.resident ? 1 : 0 )
			    + ( !value.offsets.elements.empty() || value.depth ? 2 : 0 );
			if ( value.gather )
			{
				const auto geometry = static_cast<std::size_t>(
				    std::find( gather_geometries.begin(), gather_geometries.end(),
				        value.geometry )
				    - gather_geometries.begin() );
				return gather_offset
				    + ( *value.gather * gather_geometries.size() + geometry )
				    * variants
				    + variant;
			}
			return ( ( static_cast<std::size_t>( value.lod ) * geometry_names.size()
			             + static_cast<std::size_t>( value.geometry ) )
			               * shape_names.size()
			           + shape_index( value ) )
			    * variants
			    + variant;
		}

		// ptxas 13.5 permits width-matched integer storage for floating tex/tld4
		// results and coordinate tuples without conversion. The first non-bit lane
		// sets the vector class, independent of layer, scalar coordinate, LOD and gradients.
		struct fetch_registers
		{
			std::optional<bool> integer;

			check_result check(
			    lift_context& context, register_operand reg, scalar_type type )
			{
				if ( type.kind == type_class::floating_point
				    && reg.id.index < context.scope().registers.size() )
				{
					const auto actual = context.register_type( reg.id );
					if ( !integer && actual.bits == type.bits
					    && actual.kind != type_class::bit )
					{
						integer = actual.kind == type_class::signed_integer
						    || actual.kind == type_class::unsigned_integer;
					}
					if ( integer.value_or( false ) )
					{
						type.kind = type_class::unsigned_integer;
					}
				}
				return context.check_register( reg, exact, type );
			}
		};

		read_result read_source( lift_context& context, const operand& value,
		    scalar_type type, fetch_registers* storage = nullptr )
		{
			if ( const auto* reg = std::get_if<register_id>( &value.value ) )
			{
				const register_operand source{ *reg, value.span };
				if ( auto checked = storage
				        ? storage->check( context, source, type )
				        : context.check_register( source, exact, type );
				    !checked )
				{
					return std::unexpected( std::move( checked.error() ) );
				}
				return context.read_register( *reg );
			}
			if ( !std::holds_alternative<immediate>( value.value ) )
			{
				return lift_context::failure(
				    value.span, "expected a texture register or literal" );
			}
			return context.read_operand( value, type );
		}

		// Spatial coordinates and gradients may be literal floats. Convert them
		// according to the operand type, never by truncating the double's bits.
		check_result read_vector( lift_context& context, const source_vector& source,
		    std::span<ir::expression_id> used, scalar_type type, std::size_t indexes = 0,
		    fetch_registers* storage = nullptr )
		{
			for ( std::size_t index = 0; index < source.elements.size(); ++index )
			{
				const auto& lane = source.elements[ index ];
				if ( index >= used.size() )
				{
					const auto* literal = std::get_if<immediate>( &lane.value );
					const auto padding = literal
					        && literal->kind == literal_kind::double_precision
					    ? f32
					    : b32;
					if ( auto checked
					    = context.check_operand( lane, exact, padding );
					    !checked )
					{
						return checked;
					}
					continue;
				}
				auto value = read_source(
				    context, lane, index < indexes ? u32 : type, storage );
				if ( !value )
				{
					return std::unexpected( std::move( value.error() ) );
				}
				used[ index ] = *value;
			}
			return {};
		}

		ir::texture_element lower_element( scalar_type type, std::size_t shape )
		{
			if ( shape == 2 )
			{
				return ir::texture_element::f16x2;
			}
			if ( shape == 1 )
			{
				return ir::texture_element::f16;
			}
			switch ( type.kind )
			{
			case type_class::floating_point:
				return ir::texture_element::f32;
			case type_class::signed_integer:
				return ir::texture_element::s32;
			default:
				return ir::texture_element::u32;
			}
		}

		check_result check_combination( const texture_fetch& operation, bool integer )
		{
			const bool multisample = is_multisample( operation.geometry );
			const bool cube = operation.geometry == texture_geometry::cube
			    || operation.geometry == texture_geometry::array_cube;
			if ( multisample && !integer )
			{
				return lift_context::failure( operation.coordinates.span,
				    "multisample textures require .s32 coordinates" );
			}
			if ( multisample
			    && ( operation.lod == texture_lod::level
			        || operation.lod == texture_lod::gradient ) )
			{
				return lift_context::failure( operation.coordinates.span,
				    "multisample textures take no .level or .grad" );
			}
			if ( integer && ( operation.gather || cube ) )
			{
				return lift_context::failure( operation.coordinates.span,
				    "tld4 and cubemaps require .f32 coordinates" );
			}
			if ( integer && !multisample && operation.depth )
			{
				return lift_context::failure( operation.depth->span,
				    "depth compare requires .f32 coordinates" );
			}
			if ( cube && !operation.offsets.elements.empty() )
			{
				return lift_context::failure( operation.offsets.span,
				    "cubemap textures take no offset vector" );
			}
			if ( operation.depth
			    && ( multisample || operation.geometry == texture_geometry::d3 ) )
			{
				return lift_context::failure( operation.depth->span,
				    "3d and multisample textures take no depth-compare operand" );
			}
			return {};
		}
	}

	std::span<const instruction_rule> texture_rules()
	{
		return rules;
	}

	instruction_view describe( const texture_fetch& value )
	{
		return { &rules[ fetch_index( value ) ], { value.type }, 1, { &value.handle } };
	}

	instruction_view describe( const texture_query& value )
	{
		return { &rules[ ( value.level ? level_offset : query_offset )
		             + std::to_underlying( value.attribute ) ],
		    { value.type }, 1, { &value.destination, &value.handle } };
	}

	instruction_view describe( const opaque_type_test& value )
	{
		return { &rules[ type_test_offset + std::to_underlying( value.type ) ], {}, 0,
		    { &value.destination, &value.handle } };
	}

	// On sm_120, tex offsets wrap to 4 bits, tld4 to 6. CUDA textures ignore depth
	// compare. .f16 rounds the .f32 result to nearest even (NaN reads 0x7fff).
	// .s32 coordinates ignore filter and address modes. Out-of-range indexes and
	// layers read zero unless .level clamps indexes to the mip and layers as unsigned
	// values to the last layer. Invalid mip levels still read zero.
	// tex.grad treats spatial words as float bits except on 1D buffers and arrays,
	// where .s32 gradients returned resident zero texels. Do not fold this to zero.
	// Other 1D buffer fetches ignore offsets and LOD (.level clamps x).
	lower_result lower( lift_context& context, const texture_fetch& operation )
	{
		const auto coordinate = operation.coordinate_type;
		const bool integer = coordinate == s32;
		if ( coordinate != f32 && !integer )
		{
			return lift_context::failure( operation.coordinates.span,
			    "texture coordinates must be .f32 or .s32" );
		}
		if ( auto checked = check_combination( operation, integer ); !checked )
		{
			return std::unexpected( std::move( checked.error() ) );
		}
		const auto shape = shape_index( operation );
		ir::texture_fetch result{};
		bool any_destination = false;
		fetch_registers destinations;
		for ( std::size_t index = 0; index < operation.destination.count; ++index )
		{
			const auto& lane = operation.destination.elements[ index ];
			if ( lane.sink() )
			{
				continue;
			}
			// ISA 6.4.3: repeated live destinations have undefined behavior.
			for ( std::size_t earlier = 0; earlier < index; ++earlier )
			{
				const auto& other = result.destinations[ earlier ];
				if ( other && other->index == lane.id->index )
				{
					return lift_context::failure(
					    lane.span, "texture destinations must be distinct" );
				}
			}
			if ( auto checked = destinations.check(
			         context, { *lane.id, lane.span }, operation.type );
			    !checked )
			{
				return std::unexpected( std::move( checked.error() ) );
			}
			result.destinations[ index ] = ir::variable_id{ lane.id->index };
			any_destination = true;
		}
		if ( !any_destination )
		{
			return lift_context::failure( operation.destination.span,
			    "texture fetch must retain at least one result" );
		}
		if ( operation.resident )
		{
			if ( auto checked = context.check_register(
			         { *operation.resident->id, operation.resident->span }, predicate,
			         { type_class::predicate, 1 } );
			    !checked )
			{
				return std::unexpected( std::move( checked.error() ) );
			}
		}
		const auto geometry = static_cast<std::size_t>( operation.geometry );
		const std::size_t used = coordinate_counts[ geometry ];
		result.geometry = static_cast<ir::texture_geometry>( operation.geometry );
		result.lod = static_cast<ir::texture_lod>( std::to_underlying( operation.lod ) );
		result.element = lower_element( operation.type, shape );
		result.integer_coordinates = integer;
		result.gather = operation.gather;
		result.handle = context.read_register( operation.handle.id );
		result.coordinate_count = static_cast<std::uint8_t>( used );
		// Sample number and/or layer precede the spatial coordinates.
		const std::size_t indexes
		    = operation.geometry == texture_geometry::array_multisample2d            ? 2
		    : is_array( operation.geometry ) || is_multisample( operation.geometry ) ? 1
		                                                                             : 0;
		const auto& coordinates = operation.coordinates;
		const bool scalar = coordinates.elements.size() == 1
		    && coordinates.span.offset == coordinates.elements[ 0 ].span.offset;
		fetch_registers spatial;
		if ( auto checked = read_vector( context, coordinates,
		         std::span( result.coordinates ).first( used ), coordinate, indexes,
		         scalar ? nullptr : &spatial );
		    !checked )
		{
			return std::unexpected( std::move( checked.error() ) );
		}
		if ( operation.lod == texture_lod::level )
		{
			// The level follows .ctype: an .s32 level index with integer coordinates.
			auto level = read_source( context, operation.level, coordinate );
			if ( !level )
			{
				return std::unexpected( std::move( level.error() ) );
			}
			result.level = *level;
		}
		if ( operation.lod == texture_lod::gradient )
		{
			const std::size_t gradients = gradient_counts[ geometry ];
			result.gradient_count = static_cast<std::uint8_t>( gradients );
			if ( auto checked = read_vector( context, operation.gradient_x,
			         std::span( result.gradient_x ).first( gradients ), f32 );
			    !checked )
			{
				return std::unexpected( std::move( checked.error() ) );
			}
			if ( auto checked = read_vector( context, operation.gradient_y,
			         std::span( result.gradient_y ).first( gradients ), f32 );
			    !checked )
			{
				return std::unexpected( std::move( checked.error() ) );
			}
		}
		if ( !operation.offsets.elements.empty() )
		{
			// Registers or integer immediates; measured on sm_120, an immediate offset acts
			// as a register holding the same value (also outside the ISA's -8..7).
			const std::size_t used = offset_counts[ geometry ];
			for ( std::size_t index = 0; index < operation.offsets.elements.size();
			    ++index )
			{
				const auto& element = operation.offsets.elements[ index ];
				if ( const auto* literal = std::get_if<immediate>( &element.value );
				    literal != nullptr
				    && ( literal->kind != literal_kind::integer
				        || ( literal->value > 0xffffffffu
				            && literal->value < 0xffffffff80000000u ) ) )
				{
					return lift_context::failure( element.span,
					    "texture offsets must be registers or 32-bit "
					    "integers" );
				}
				if ( auto checked = context.check_operand(
				         element, exact, index < used ? s32 : b32 );
				    !checked )
				{
					return std::unexpected( std::move( checked.error() ) );
				}
			}
			ir::texture_offsets offsets{};
			for ( std::size_t index = 0; index < offsets.values.size(); ++index )
			{
				if ( index >= used )
				{
					offsets.values[ index ] = offsets.values[ used - 1 ];
					continue;
				}
				const auto& element = operation.offsets.elements[ index ];
				offsets.values[ index ] = context.read_operand( element, 32u );
				if ( std::holds_alternative<immediate>( element.value ) )
				{
					offsets.immediate_mask
					    |= static_cast<std::uint8_t>( 1u << index );
				}
			}
			result.offsets = offsets;
		}
		if ( operation.depth )
		{
			// ptxas accepts a lone trailing integer but omits .DC in the cubin.
			// With offsets it rejects the same register outright.
			auto depth = read_source( context, *operation.depth, f32 );
			if ( !depth )
			{
				return std::unexpected( std::move( depth.error() ) );
			}
			result.depth = *depth;
		}
		if ( operation.resident )
		{
			result.resident = ir::variable_id{ operation.resident->id->index };
		}
		return result;
	}

	lower_result lower( lift_context& context, const texture_query& operation )
	{
		ir::resource_query query{};
		query.attribute = static_cast<ir::resource_attribute>(
		    std::to_underlying( operation.attribute ) );
		query.handle = context.read_register( operation.handle.id );
		if ( operation.level )
		{
			if ( auto checked = context.check_operand( operation.lod, exact, u32 );
			    !checked )
			{
				return std::unexpected( std::move( checked.error() ) );
			}
			query.level = context.read_operand( operation.lod, 32u );
		}
		return lift_context::assign(
		    operation.destination.id, context.append( ir::width::b32, query ) );
	}

	// PTX ISA 9.7.12.6; measured on sm_120, texture and surface object handles are not
	// opaque variables, so the result is false for them.
	lower_result lower( lift_context& context, const opaque_type_test& operation )
	{
		const auto value = context.append( ir::width::b1,
		    ir::opaque_type_test{
		        static_cast<ir::opaque_type>( std::to_underlying( operation.type ) ),
		        context.read_register( operation.handle.id ) } );
		return lift_context::assign( operation.destination.id, value );
	}
}
