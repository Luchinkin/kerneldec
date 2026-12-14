// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires
// multisample textures or indirect .texref handles for non-dimension txq attributes).
// The driver rejected modules with non-dimension suq queries at load time.
#include "texture.hh"

#include "nodes.hh"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

namespace kerneldec::cuda::render
{
	namespace
	{
		constexpr std::array<std::string_view, 7> function_names{ "tex1D", "tex2D", "tex3D",
		    "tex1DLayered", "tex2DLayered", "texCubemap", "texCubemapLayered" };
		constexpr std::array<std::string_view, 4> lod_suffixes{ "", "", "Lod", "Grad" };
		constexpr std::array<std::string_view, 3> vector_types{ "float4", "int4", "uint4" };
		constexpr std::array<std::string_view, 14> attribute_names{ "width", "height",
		    "depth", "channel_data_type", "channel_order", "normalized_coords",
		    "array_size", "num_mipmap_levels", "num_samples", "filter_mode", "addr_mode_0",
		    "addr_mode_1", "addr_mode_2", "memory_layout" };
		constexpr std::array<std::string_view, 3> opaque_names{
		    "texref", "samplerref", "surfref" };

		constexpr std::array<std::string_view, 4> ptx_lods{
		    "", ".base", ".level", ".grad" };
		constexpr std::array<std::string_view, 9> ptx_geometries{
		    ".1d", ".2d", ".3d", ".a1d", ".a2d", ".cube", ".acube", ".2dms", ".a2dms" };
		constexpr std::array<std::string_view, 5> ptx_elements{
		    ".v4.f32", ".v4.s32", ".v4.u32", ".v4.f16", ".v2.f16x2" };
		// PTX vector sizes of the coordinate, gradient and offset operands per geometry.
		constexpr std::array<std::size_t, 9> coordinate_vectors{
		    1, 2, 4, 2, 4, 4, 4, 4, 4 };
		constexpr std::array<std::size_t, 9> gradient_vectors{ 1, 2, 4, 1, 2, 4, 4, 0, 0 };
		constexpr std::array<std::size_t, 9> offset_vectors{ 1, 2, 4, 1, 2, 0, 0, 2, 2 };
		constexpr std::array<std::size_t, 9> offset_counts{ 1, 2, 3, 1, 2, 0, 0, 2, 2 };

		// CUDA has no wrappers for txq, txq.level or suq.
		template <ir::resource_attribute Attribute, bool Surface, bool Level>
		void write_query( ir::width, std::string_view prefix, std::string& output )
		{
			const auto attribute = attribute_names[ std::to_underlying( Attribute ) ];
			const std::string_view mnemonic = Surface ? "suq"
			    : Level                               ? "txq_level"
			                                          : "txq";
			output += "\nstatic __device__ inline std::uint32_t ";
			output += prefix;
			output += mnemonic;
			output += '_';
			output += attribute;
			output += "(std::uint64_t handle";
			output += Level ? ", std::uint32_t level" : "";
			output += ")\n{\n    std::uint32_t value;\n    asm volatile(\"";
			output += Surface ? "suq." : Level ? "txq.level." : "txq.";
			output += attribute;
			output += Level ? ".b32 %0, [%1], %2;\" : \"=r\"(value) : \"l\"(handle), "
			                  "\"r\"(level));\n"
			                : ".b32 %0, [%1];\" : \"=r\"(value) : \"l\"(handle));\n";
			output += "    return value;\n}\n";
		}

		template <ir::opaque_type Type>
		void write_type_test( ir::width, std::string_view prefix, std::string& output )
		{
			const auto name = opaque_names[ std::to_underlying( Type ) ];
			output += "\nstatic __device__ inline bool ";
			output += prefix;
			output += "istypep_";
			output += name;
			output += "(std::uint64_t handle)\n{\n    std::uint32_t value;\n    asm "
			          "volatile(\"{\\n\\t.reg .pred p;\\n\\tistypep.";
			output += name;
			output += " p, %1;\\n\\tselp.u32 %0, 1, 0, p;\\n\\t}\" : \"=r\"(value) : "
			          "\"l\"(handle));\n    return value != 0u;\n}\n";
		}

		template <bool Surface, bool Level, std::size_t... Index>
		constexpr auto query_writers( std::index_sequence<Index...> )
		{
			return std::array<helper_writer, sizeof...( Index )>{
			    write_query<static_cast<ir::resource_attribute>( Index ), Surface,
			        Level>... };
		}

		void float_argument( context& renderer, ir::expression_id value )
		{
			if ( renderer.try_float( value ) )
			{
				return;
			}
			renderer.output() += "__uint_as_float(";
			renderer.argument( value );
			renderer.output() += ')';
		}

		void integer_argument( context& renderer, ir::expression_id value )
		{
			renderer.require_helper( write_signed_bits, ir::width::b32 );
			auto& output = renderer.output();
			output += renderer.prefix();
			output += "s32(";
			renderer.argument( value );
			output += ')';
		}

		void gradient_argument( context& renderer, const ir::texture_fetch& operation,
		    const std::array<ir::expression_id, 3>& gradient )
		{
			auto& output = renderer.output();
			if ( operation.gradient_count == 1 )
			{
				float_argument( renderer, gradient[ 0 ] );
				return;
			}
			output += operation.gradient_count == 2 ? "make_float2(" : "make_float4(";
			for ( std::size_t index = 0; index < operation.gradient_count; ++index )
			{
				if ( index != 0 )
				{
					output += ", ";
				}
				float_argument( renderer, gradient[ index ] );
			}
			output += operation.gradient_count == 3 ? ", 0.0f)" : ")";
		}

		[[nodiscard]] bool is_multisample( ir::texture_geometry geometry ) noexcept
		{
			return geometry == ir::texture_geometry::multisample2d
			    || geometry == ir::texture_geometry::array_multisample2d;
		}

		void emit_function( context& renderer, const ir::texture_fetch& operation )
		{
			auto& output = renderer.output();
			const auto element = std::to_underlying( operation.element );
			const bool array = operation.geometry == ir::texture_geometry::array1d
			    || operation.geometry == ir::texture_geometry::array2d
			    || operation.geometry == ir::texture_geometry::array_cube;
			// Elide unused channel copies, never the fetch or its residency flag.
			const auto copied = [ & ]( std::size_t index )
			{
				const auto destination = operation.destinations[ index ];
				return destination && !renderer.elided( destination->index );
			};
			bool texel = false;
			for ( std::size_t index = 0; index < operation.destinations.size();
			    ++index )
			{
				texel = texel || copied( index );
			}
			output += '{';
			if ( operation.resident )
			{
				output += " bool ";
				output += renderer.prefix();
				output += "resident;";
			}
			if ( texel )
			{
				output += " const ";
				output += vector_types[ element ];
				output += ' ';
				output += renderer.prefix();
				output += "texel = ";
			}
			else
			{
				output += ' ';
			}
			if ( operation.gather )
			{
				output += "tex2Dgather";
			}
			else if ( operation.integer_coordinates )
			{
				output += "tex1Dfetch";
			}
			else
			{
				output
				    += function_names[ std::to_underlying( operation.geometry ) ];
				output += lod_suffixes[ std::to_underlying( operation.lod ) ];
			}
			output += '<';
			output += vector_types[ element ];
			output += ">(";
			renderer.argument( operation.handle );
			for ( std::size_t index = array ? 1 : 0; index < operation.coordinate_count;
			    ++index )
			{
				output += ", ";
				if ( operation.integer_coordinates )
				{
					integer_argument(
					    renderer, operation.coordinates[ index ] );
				}
				else
				{
					float_argument( renderer, operation.coordinates[ index ] );
				}
			}
			if ( array )
			{
				output += ", ";
				integer_argument( renderer, operation.coordinates[ 0 ] );
			}
			if ( operation.lod == ir::texture_lod::level )
			{
				output += ", ";
				float_argument( renderer, operation.level );
			}
			else if ( operation.lod == ir::texture_lod::gradient )
			{
				output += ", ";
				gradient_argument( renderer, operation, operation.gradient_x );
				output += ", ";
				gradient_argument( renderer, operation, operation.gradient_y );
			}
			if ( operation.resident )
			{
				output += ", &";
				output += renderer.prefix();
				output += "resident";
			}
			if ( operation.gather )
			{
				output += ", ";
				output += static_cast<char>( '0' + *operation.gather );
			}
			output += ");";
			for ( std::size_t index = 0; index < operation.destinations.size();
			    ++index )
			{
				if ( !copied( index ) )
				{
					continue;
				}
				output += ' ';
				renderer.name( 'r', operation.destinations[ index ]->index );
				output += " = ";
				switch ( operation.element )
				{
				case ir::texture_element::f32:
					output += "__float_as_uint(";
					break;
				case ir::texture_element::s32:
					output += "static_cast<std::uint32_t>(";
					break;
				default:
					break;
				}
				output += renderer.prefix();
				output += "texel.";
				output += "xyzw"[ index ];
				output
				    += operation.element == ir::texture_element::u32 ? ";" : ");";
			}
			if ( operation.resident )
			{
				output += ' ';
				renderer.name( 'r', operation.resident->index );
				output += " = ";
				output += renderer.prefix();
				output += "resident;";
			}
			output += " }";
		}

		// No CUDA function spells `.f16`/`.f16x2` results, offsets, depth compare, tld4 on
		// a2d/cube/acube, multisample geometries, or residency on the other geometries.
		void emit_instruction( context& renderer, const ir::texture_fetch& operation )
		{
			const auto geometry = static_cast<std::size_t>( operation.geometry );
			const std::size_t results
			    = operation.element == ir::texture_element::f16x2 ? 2 : 4;
			const auto outputs = std::count_if( operation.destinations.begin(),
			    operation.destinations.end(),
			    []( auto lane ) { return lane.has_value(); } );
			resource_asm instruction( renderer, static_cast<std::size_t>( outputs ),
			    operation.resident.has_value() );
			if ( operation.gather )
			{
				instruction.text( "tld4." );
				instruction.text(
				    std::string_view( "rgba" ).substr( *operation.gather, 1 ) );
			}
			else
			{
				instruction.text( "tex" );
				instruction.text( ptx_lods[ std::to_underlying( operation.lod ) ] );
			}
			instruction.text( ptx_geometries[ geometry ] );
			instruction.text( ptx_elements[ std::to_underlying( operation.element ) ] );
			instruction.text( operation.integer_coordinates ? ".s32 {" : ".f32 {" );
			for ( std::size_t index = 0; index < results; ++index )
			{
				instruction.text( index == 0 ? "" : ", " );
				if ( const auto destination = operation.destinations[ index ] )
				{
					instruction.output( *destination );
				}
				else
				{
					instruction.text( "_" );
				}
			}
			instruction.text( "}" );
			if ( operation.resident )
			{
				instruction.resident_marker();
			}
			instruction.text( ", [" );
			instruction.input( operation.handle );
			instruction.text( ", " );
			instruction.vector( operation.coordinates.data(),
			    operation.coordinate_count, coordinate_vectors[ geometry ] );
			instruction.text( "]" );
			if ( operation.lod == ir::texture_lod::level )
			{
				instruction.text( ", " );
				instruction.input( operation.level );
			}
			else if ( operation.lod == ir::texture_lod::gradient )
			{
				for ( const auto* gradient :
				    { &operation.gradient_x, &operation.gradient_y } )
				{
					instruction.text( ", " );
					instruction.vector( gradient->data(),
					    operation.gradient_count,
					    gradient_vectors[ geometry ] );
				}
			}
			if ( operation.offsets )
			{
				const auto& offsets = *operation.offsets;
				const auto count = offset_counts[ geometry ];
				instruction.text( ", {" );
				for ( std::size_t index = 0; index < offset_vectors[ geometry ];
				    ++index )
				{
					const auto used = std::min( index, count - 1 );
					instruction.text( index == 0 ? "" : ", " );
					if ( ( offsets.immediate_mask >> used & 1u ) != 0 )
					{
						const auto value = static_cast<std::int32_t>(
						    static_cast<std::uint32_t>(
						        std::get<ir::constant>(
						            renderer.at( offsets.values[ used ] )
						                .operation )
						            .value ) );
						instruction.text( std::to_string( value ) );
					}
					else
					{
						instruction.input( offsets.values[ used ] );
					}
				}
				instruction.text( "}" );
			}
			if ( operation.depth )
			{
				instruction.text( ", " );
				instruction.input( *operation.depth );
			}
			instruction.finish( operation.resident, false );
		}

		[[nodiscard]] std::string_view constraint( ir::width type ) noexcept
		{
			switch ( type )
			{
			case ir::width::b64:
				return "l";
			case ir::width::b32:
				return "r";
			default:
				return "h";
			}
		}
	}

	bool texture_function( const ir::texture_fetch& operation ) noexcept
	{
		// CUDA emits the implicit form even for level zero. Keep an explicit
		// .base, and never turn an integer .level into a tex1Dfetch.
		if ( operation.lod == ir::texture_lod::base
		    || operation.element == ir::texture_element::f16
		    || operation.element == ir::texture_element::f16x2 || operation.offsets
		    || operation.depth || is_multisample( operation.geometry )
		    || ( operation.integer_coordinates
		        && ( operation.geometry != ir::texture_geometry::d1
		            || operation.lod != ir::texture_lod::implicit ) ) )
		{
			return false;
		}
		// A CUDA object function always returns all four lanes. Keep PTX
		// discards in their original channel positions, including gathers.
		if ( std::ranges::any_of(
		         operation.destinations, []( const auto& lane ) { return !lane; } ) )
		{
			return false;
		}
		if ( operation.gather )
		{
			return operation.geometry == ir::texture_geometry::d2;
		}
		return !operation.resident || operation.geometry == ir::texture_geometry::d2
		    || operation.geometry == ir::texture_geometry::d3
		    || operation.geometry == ir::texture_geometry::array2d;
	}

	void write_signed_bits( ir::width, std::string_view prefix, std::string& output )
	{
		output += "\nstatic __device__ inline int ";
		output += prefix;
		output += "s32(std::uint32_t x)\n{\n    return "
		          "__float_as_int(__uint_as_float(x));\n}\n";
	}

	resource_asm::resource_asm( context& renderer, std::size_t outputs, bool resident )
	    : renderer_( renderer )
	    , output_count_( outputs + ( resident ? 1 : 0 ) )
	    , resident_( resident )
	{
	}

	void resource_asm::text( std::string_view value )
	{
		instruction_ += value;
	}

	void resource_asm::output( ir::variable_id destination )
	{
		instruction_ += '%';
		instruction_ += decimal( outputs_.size() );
		outputs_.push_back( destination );
	}

	void resource_asm::resident_marker()
	{
		instruction_ += "|p";
	}

	void resource_asm::input( ir::expression_id value )
	{
		instruction_ += '%';
		instruction_ += decimal( output_count_ + inputs_.size() );
		inputs_.push_back( value );
	}

	void resource_asm::vector(
	    const ir::expression_id* values, std::size_t count, std::size_t padded )
	{
		instruction_ += '{';
		for ( std::size_t index = 0; index < count; ++index )
		{
			instruction_ += index == 0 ? "" : ", ";
			input( values[ index ] );
		}
		const auto last = decimal( output_count_ + inputs_.size() - 1 );
		for ( std::size_t index = count; index < padded; ++index )
		{
			instruction_ += ", %";
			instruction_ += last;
		}
		instruction_ += '}';
	}

	void resource_asm::finish( std::optional<ir::variable_id> resident, bool memory )
	{
		auto& output = renderer_.output();
		const auto& widths = renderer_.kernel().variables;
		const auto narrow = [ & ]( ir::variable_id destination )
		{ return widths[ destination.index ] == ir::width::b8; };
		const bool scoped
		    = resident_ || std::any_of( outputs_.begin(), outputs_.end(), narrow );
		if ( scoped )
		{
			output += "{ ";
			for ( std::size_t index = 0; index < outputs_.size(); ++index )
			{
				if ( narrow( outputs_[ index ] ) )
				{
					output += "std::uint16_t ";
					output += renderer_.prefix();
					output += "byte";
					output += decimal( index );
					output += "; ";
				}
			}
			if ( resident_ )
			{
				output += "std::uint32_t ";
				output += renderer_.prefix();
				output += "resident; ";
			}
		}
		output += "asm volatile(\"";
		if ( resident_ )
		{
			output += "{\\n\\t.reg .pred p;\\n\\t";
		}
		output += instruction_;
		output += ';';
		if ( resident_ )
		{
			output += "\\n\\tselp.u32 %";
			output += decimal( outputs_.size() );
			output += ", 1, 0, p;\\n\\t}";
		}
		output += "\" :";
		for ( std::size_t index = 0; index < outputs_.size(); ++index )
		{
			const auto destination = outputs_[ index ];
			output += index == 0 ? " \"=" : ", \"=";
			output += constraint( widths[ destination.index ] );
			output += "\"(";
			if ( narrow( destination ) )
			{
				output += renderer_.prefix();
				output += "byte";
				output += decimal( index );
			}
			else
			{
				renderer_.name( 'r', destination.index );
			}
			output += ')';
		}
		if ( resident_ )
		{
			output += outputs_.empty() ? " \"=r\"(" : ", \"=r\"(";
			output += renderer_.prefix();
			output += "resident)";
		}
		output += " :";
		for ( std::size_t index = 0; index < inputs_.size(); ++index )
		{
			const auto value = inputs_[ index ];
			const auto type = renderer_.at( value ).type;
			output += index == 0 ? " \"" : ", \"";
			output += constraint( type );
			output += "\"(";
			if ( type == ir::width::b8 )
			{
				renderer_.cast( value, ir::width::b16 );
			}
			else
			{
				renderer_.expression( value );
			}
			output += ')';
		}
		if ( memory )
		{
			output += " : \"memory\"";
		}
		output += ')';
		if ( !scoped )
		{
			return;
		}
		output += ';';
		for ( std::size_t index = 0; index < outputs_.size(); ++index )
		{
			if ( narrow( outputs_[ index ] ) )
			{
				output += ' ';
				renderer_.name( 'r', outputs_[ index ].index );
				output += " = static_cast<std::uint8_t>(";
				output += renderer_.prefix();
				output += "byte";
				output += decimal( index );
				output += ");";
			}
		}
		if ( resident )
		{
			output += ' ';
			renderer_.name( 'r', resident->index );
			output += " = ";
			output += renderer_.prefix();
			output += "resident != 0u;";
		}
		output += " }";
	}

	void emit( context& renderer, const ir::texture_fetch& operation )
	{
		if ( texture_function( operation ) )
		{
			emit_function( renderer, operation );
			return;
		}
		emit_instruction( renderer, operation );
	}

	void emit( context& renderer, const ir::resource_query& operation, ir::width )
	{
		constexpr auto dimensions = std::make_index_sequence<3>{};
		// Only the first five surface attributes are contiguous in the shared enum.
		static constexpr auto surfaces = []
		{
			using enum ir::resource_attribute;
			std::array<helper_writer, attribute_names.size()> result{
			    write_query<width, true, false>, write_query<height, true, false>,
			    write_query<depth, true, false>,
			    write_query<channel_data_type, true, false>,
			    write_query<channel_order, true, false> };
			result[ std::to_underlying( array_size ) ]
			    = write_query<array_size, true, false>;
			result[ std::to_underlying( memory_layout ) ]
			    = write_query<memory_layout, true, false>;
			return result;
		}();
		static constexpr auto levels = query_writers<false, true>( dimensions );
		constexpr auto texture_count
		    = std::to_underlying( ir::resource_attribute::addr_mode_2 ) + 1;
		static constexpr auto textures
		    = query_writers<false, false>( std::make_index_sequence<texture_count>{} );
		const auto index = std::to_underlying( operation.attribute );
		renderer.require_helper( operation.surface ? surfaces[ index ]
		        : operation.level                  ? levels[ index ]
		                                           : textures[ index ],
		    ir::width::b32 );
		auto& output = renderer.output();
		output += renderer.prefix();
		output += operation.surface ? "suq" : operation.level ? "txq_level" : "txq";
		output += '_';
		output += attribute_names[ index ];
		output += '(';
		renderer.argument( operation.handle );
		if ( operation.level )
		{
			output += ", ";
			renderer.argument( *operation.level );
		}
		output += ')';
	}

	void emit( context& renderer, const ir::opaque_type_test& operation, ir::width )
	{
		switch ( operation.type )
		{
		case ir::opaque_type::texref:
			renderer.require_helper(
			    write_type_test<ir::opaque_type::texref>, ir::width::b1 );
			break;
		case ir::opaque_type::samplerref:
			renderer.require_helper(
			    write_type_test<ir::opaque_type::samplerref>, ir::width::b1 );
			break;
		case ir::opaque_type::surfref:
			renderer.require_helper(
			    write_type_test<ir::opaque_type::surfref>, ir::width::b1 );
			break;
		}
		auto& output = renderer.output();
		output += renderer.prefix();
		output += "istypep_";
		output += opaque_names[ std::to_underlying( operation.type ) ];
		output += '(';
		renderer.argument( operation.handle );
		output += ')';
	}
}
