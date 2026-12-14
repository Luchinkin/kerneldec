#include "families.hh"

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <ostream>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace kerneldec::semantics
{
	namespace
	{
		std::uint64_t move_register( const form& item, const input& values, std::size_t )
		{
			return values.a & mask( item.type.bits );
		}

		void constant_move( std::vector<form>& result, const scalar& type,
		    std::string literal, std::uint64_t value )
		{
			auto& item = result.emplace_back(
			    make_form( "mov." + type.name, type, "%d, " + std::move( literal ) ) );
			item.boundaries = standard_boundaries( type.bits );
			item.reference = lane_reference(
			    [ value ]( const form&, const input&, std::size_t ) { return value; } );
		}

		std::uint64_t single_bits( double value )
		{
			return std::bit_cast<std::uint32_t>( static_cast<float>( value ) );
		}

		std::uint64_t single_bits( std::uint64_t double_bits )
		{
			return single_bits( std::bit_cast<double>( double_bits ) );
		}

		std::string hex_literal(
		    std::string_view prefix, std::uint64_t value, unsigned digits )
		{
			std::string result( prefix );
			for ( unsigned index = digits; index-- > 0; )
			{
				result += "0123456789ABCDEF"[ ( value >> ( 4 * index ) ) & 0xf ];
			}
			return result;
		}

		std::string element_registers( unsigned count, std::string_view pattern = {} )
		{
			std::string result = "{";
			for ( unsigned index = 0; index < count; ++index )
			{
				result += index == 0 ? "" : ", ";
				result += !pattern.empty() && pattern[ index ] == '_'
				    ? std::string( "_" )
				    : "%e"
				        + std::to_string(
				            pattern.empty() ? index : pattern[ index ] - '0' );
			}
			return result + "}";
		}

		std::string element_declaration( unsigned bits )
		{
			return "\t.reg .b" + std::to_string( bits )
			    + " %e<4>;\n\t.reg .b64 %part;\n";
		}

		std::uint64_t pack_element( const input& values, unsigned index, unsigned bits )
		{
			if ( bits == 32 )
			{
				return ( index == 0 ? values.a : values.b ) & mask( 32 );
			}
			return ( values.a >> ( 16 * index ) ) & mask( bits );
		}

		void pack( std::vector<form>& result, unsigned bits, unsigned count )
		{
			const auto type = make_scalar( 'b', bits );
			const auto element_bits = bits / count;
			auto& item = result.emplace_back( make_form(
			    "mov." + type.name, type, "%d, " + element_registers( count ) ) );
			item.declarations = element_declaration( element_bits );
			item.boundaries = standard_boundaries( 64 );
			item.body = [ count, element_bits ]( const form& packed, std::ostream& out )
			{
				for ( unsigned index = 0; index < count; ++index )
				{
					if ( element_bits == 32 )
					{
						out << "\tcvt.u32.u64 %e" << index << ", "
						    << ( index == 0 ? "%raw_a" : "%raw_b" )
						    << ";\n";
						continue;
					}
					out << "\tshr.b64 %part, %raw_a, " << 16 * index
					    << ";\n\tcvt.u" << element_bits << ".u64 %e" << index
					    << ", %part;\n";
				}
				write_standard_body( packed, out );
			};
			item.reference = lane_reference(
			    [ bits, element_bits ]( const form&, const input& values, std::size_t )
			    {
				    std::uint64_t value = 0;
				    for ( unsigned index = 0; index * element_bits < bits; ++index )
				    {
					    value |= pack_element( values, index, element_bits )
					        << ( index * element_bits );
				    }
				    return value;
			    } );
		}

		std::uint64_t initial_element( unsigned index, unsigned bits )
		{
			return ( output_sentinel >> ( index * bits ) ) & mask( bits );
		}

		// Destination pattern characters name the register receiving each element ('_'
		// for a sink); the source is %a or a literal. The output packs %e0..%e{n-1}.
		void unpack( std::vector<form>& result, unsigned bits, unsigned count,
		    std::string pattern, std::string source = "%a",
		    std::uint64_t literal_value = 0 )
		{
			const auto type = make_scalar( 'b', bits );
			const auto element_bits = bits / count;
			const bool literal = source != "%a";
			auto& item = result.emplace_back( make_form( "mov." + type.name, type,
			    element_registers( count, pattern ) + ", " + source, 64 ) );
			item.declarations = element_declaration( element_bits );
			item.boundaries = standard_boundaries( bits );
			item.body
			    = [ count, element_bits ]( const form& unpacked, std::ostream& out )
			{
				for ( unsigned index = 0; index < count; ++index )
				{
					out << "\tmov.b64 %part, "
					    << initial_element( index, element_bits )
					    << ";\n\tcvt.u" << element_bits << ".u64 %e" << index
					    << ", %part;\n";
				}
				write_dispatch( out, unpacked.instruction );
				out << "done:\n\tmov.b64 %value, 0;\n";
				for ( unsigned index = 0; index < count; ++index )
				{
					out << "\tcvt.u64.u" << element_bits << " %part, %e"
					    << index << ";\n\tshl.b64 %part, %part, "
					    << index * element_bits
					    << ";\n\tor.b64 %value, %value, %part;\n";
				}
				out << "\tst.global.u64 [%out], %value;\n";
			};
			item.reference
			    = [ count, element_bits, pattern, literal, literal_value ]( const form&,
			          std::span<const input> launch_inputs, std::size_t thread,
			          unsigned guard_mode ) -> std::uint64_t
			{
				const auto& values = launch_inputs[ thread ];
				std::array<std::uint64_t, 4> elements{};
				for ( unsigned index = 0; index < count; ++index )
				{
					elements[ index ] = initial_element( index, element_bits );
				}
				if ( is_active( values, guard_mode ) )
				{
					const auto source = literal ? literal_value : values.a;
					for ( unsigned index = 0; index < count; ++index )
					{
						if ( pattern[ index ] != '_' )
						{
							elements[ static_cast<unsigned>(
							    pattern[ index ] - '0' ) ]
							    = ( source >> ( index * element_bits ) )
							    & mask( element_bits );
						}
					}
				}
				std::uint64_t value = 0;
				for ( unsigned index = 0; index < count; ++index )
				{
					value |= elements[ index ] << ( index * element_bits );
				}
				return value;
			};
		}

		// The mapping refers to original inputs even when the destination aliases the source.
		void vector_copy( std::vector<form>& result, const scalar& type,
		    std::string_view operands, std::string_view mapping,
		    std::array<std::uint64_t, 2> literals = {} )
		{
			const auto count = mapping.size();
			const auto vector = "v" + std::to_string( count );
			const auto bits = std::to_string( type.bits );
			auto& item = result.emplace_back(
			    make_form( "mov." + vector + "." + type.name, type, operands ) );
			item.declarations = "\t.reg ." + vector + " .b" + bits + " %v, %initial;\n";
			item.boundaries = standard_boundaries( type.bits );
			item.body = [ count, bits ]( const form& copy, std::ostream& out )
			{
				out << "\tmov.v" << count << ".b" << bits << " %initial, "
				    << ( count == 2 ? "{%a,%b}" : "{%a,%b,%c,%d}" ) << ";\n"
				    << "\tmov.v" << count << ".b" << bits << " %v, %initial;\n";
				write_dispatch( out, copy.instruction );
				out << "done:\n\tand.b32 %temp, %index, " << count - 1
				    << ";\n\tmov.b" << bits << " %d, %v.x;\n";
				for ( std::size_t lane = 1; lane < count; ++lane )
				{
					out << "\tsetp.eq.u32 %condition, %temp, " << lane
					    << ";\n\tselp.b" << bits << " %d, %v." << "xyzw"[ lane ]
					    << ", %d, %condition;\n";
				}
				write_value( out, copy );
				out << "\tst.global.u64 [%out], %value;\n";
			};
			item.reference
			    = [ mapping = std::string( mapping ), literals ]( const form& copy,
			          std::span<const input> inputs, std::size_t thread, unsigned mode )
			{
				const auto& values = inputs[ thread ];
				const std::array initial{
				    values.a, values.b, values.c, output_sentinel };
				const auto lane = thread % mapping.size();
				const auto source
				    = is_active( values, mode ) ? mapping[ lane ] : "abcd"[ lane ];
				const auto value = source < 'a'
				    ? literals[ static_cast<unsigned>( source - '0' ) ]
				    : initial[ static_cast<unsigned>( source - 'a' ) ];
				return value & mask( copy.type.bits );
			};
		}

		// Observe low and high words independently of the alternating guard inputs.
		void wide_source( std::vector<form>& result, std::string_view source,
		    std::array<std::uint64_t, 2> words = {} )
		{
			const bool copy = source == "%z";
			auto& item = result.emplace_back( make_form(
			    "mov.b128", make_scalar( 'b', 64 ), "%w, " + std::string( source ) ) );
			item.declarations = "\t.reg .b128 %w;\n\t.reg .b64 %high;\n";
			if ( copy )
			{
				item.declarations += "\t.reg .b128 %z;\n";
			}
			item.boundaries = standard_boundaries( 64 );
			item.body = [ copy ]( const form& moved, std::ostream& out )
			{
				if ( copy )
				{
					out << "\tmov.b128 %z, {%a,%b};\n";
				}
				out << "\tmov.b64 %high, " << ~output_sentinel
				    << ";\n\tmov.b128 %w, {%d,%high};\n";
				write_dispatch( out, moved.instruction );
				out << "done:\n\tmov.b128 {%d,%high}, %w;\n"
				       "\tand.b32 %temp, %index, 2;\n\tsetp.ne.u32 %condition, "
				       "%temp, 0;\n"
				       "\tselp.b64 %value, %high, %d, %condition;\n"
				       "\tst.global.u64 [%out], %value;\n";
			};
			item.reference
			    = [ copy, words ]( const form&, std::span<const input> inputs,
			          std::size_t thread, unsigned mode )
			{
				const auto& values = inputs[ thread ];
				const auto high = thread / 2 % 2;
				if ( !is_active( values, mode ) )
				{
					return high ? ~output_sentinel : output_sentinel;
				}
				return copy ? ( high ? values.b : values.a ) : words[ high ];
			};
		}

		// `elements` names each register or `_` for a sink. Even threads report
		// the low 64 bits, odd threads the high 64 bits of the packed or unpacked result.
		void wide_move( std::vector<form>& result, bool packing, unsigned count,
		    std::string_view elements )
		{
			const unsigned element_bits = 128 / count;
			const auto name = [ count ]( char element )
			{
				return element == '_'
				    ? std::string( "_" )
				    : ( count == 2 ? "%x" : "%y" ) + std::string( 1, element );
			};
			std::string list = "{";
			for ( unsigned index = 0; index < count; ++index )
			{
				list += ( index == 0 ? "" : ", " ) + name( elements[ index ] );
			}
			list += "}";
			auto& item = result.emplace_back( make_form( "mov.b128",
			    make_scalar( 'b', 64 ), packing ? "%w, " + list : list + ", %w", 64 ) );
			item.declarations
			    = "\t.reg .b128 %w;\n\t.reg .b64 %low, %high, %x<2>;\n\t.reg "
			      ".b32 %y<4>;\n\t.reg .pred %odd;\n";
			item.boundaries = standard_boundaries( 64 );
			item.body = [ packing, count ]( const form& moved, std::ostream& out )
			{
				out << "\tand.b32 %temp, %index, 1;\n\tsetp.ne.u32 %odd, %temp, "
				       "0;\n"
				    << "\tmov.b64 %low, " << output_sentinel
				    << ";\n\tmov.b64 %high, " << ~output_sentinel << ";\n";
				out << "\tmov.b64 %x0, %low;\n\tmov.b64 %x1, %high;\n"
				       "\tmov.b64 {%y0, %y1}, %low;\n\tmov.b64 {%y2, %y3}, "
				       "%high;\n";
				if ( packing )
				{
					out << "\tmov.b128 %w, {%low, %high};\n";
					if ( count == 2 )
					{
						out << "\tmov.b64 %x0, %raw_a;\n\tmov.b64 %x1, "
						       "%raw_b;\n";
					}
					else
					{
						out << "\tmov.b64 {%y0, %y1}, %raw_a;\n\tmov.b64 "
						       "{%y2, %y3}, "
						       "%raw_b;\n";
					}
				}
				else
				{
					out << "\tmov.b128 %w, {%raw_a, %raw_b};\n";
				}
				write_dispatch( out, moved.instruction );
				out << "done:\n";
				if ( packing )
				{
					if ( count == 2 )
					{
						out << "\tmov.b128 {%y0, %y1, %y2, %y3}, "
						       "%w;\n\tmov.b64 %low, "
						       "{%y0, %y1};\n\tmov.b64 %high, {%y2, "
						       "%y3};\n";
					}
					else
					{
						out << "\tmov.b128 {%low, %high}, %w;\n";
					}
				}
				else if ( count == 2 )
				{
					out << "\tmov.b64 %low, %x0;\n\tmov.b64 %high, %x1;\n";
				}
				else
				{
					out << "\tmov.b64 %low, {%y0, %y1};\n\tmov.b64 %high, "
					       "{%y2, %y3};\n";
				}
				out << "\tselp.b64 %value, %high, %low, %odd;\n\tst.global.u64 "
				       "[%out], "
				       "%value;\n";
			};
			item.reference
			    = [ packing, count, element_bits, elements = std::string( elements ) ](
			          const form&, std::span<const input> inputs, std::size_t thread,
			          unsigned mode ) -> std::uint64_t
			{
				std::array<std::uint64_t, 2> words{
				    output_sentinel, ~output_sentinel };
				const auto& values = inputs[ thread ];
				if ( is_active( values, mode ) )
				{
					const std::array<std::uint64_t, 2> data{
					    values.a, values.b };
					for ( unsigned index = 0; index < count; ++index )
					{
						if ( !packing && elements[ index ] == '_' )
						{
							continue;
						}
						const auto position = index * element_bits;
						const auto field = mask( element_bits )
						    << ( position % 64 );
						auto& word = words[ position / 64 ];
						word = ( word & ~field )
						    | ( data[ position / 64 ] & field );
					}
				}
				return words[ thread % 2 ];
			};
		}
	}

	std::vector<form> move_forms()
	{
		std::vector<form> result;
		for ( const auto& t : std::array{ make_scalar( 'b', 16 ), make_scalar( 'b', 32 ),
		          make_scalar( 'b', 64 ), make_scalar( 'u', 16 ), make_scalar( 'u', 32 ),
		          make_scalar( 'u', 64 ), make_scalar( 's', 16 ), make_scalar( 's', 32 ),
		          make_scalar( 's', 64 ), make_scalar( 'f', 32 ), make_scalar( 'f', 64 ),
		          scalar{ "pred", 1, false } } )
		{
			if ( t.bits != 1 )
			{
				vector_copy( result, t, "%v, {%v.y,%v.x}", "ba" );
				if ( t.bits <= 32 )
				{
					vector_copy(
					    result, t, "%v, {%v.y,%v.z,%v.w,%v.x}", "bcda" );
				}
			}
			const auto boundaries = standard_boundaries( t.bits );
			auto& moved
			    = result.emplace_back( make_form( "mov." + t.name, t, "%d, %a" ) );
			moved.boundaries = boundaries;
			moved.reference = lane_reference( move_register );
			if ( t.name.front() == 'f' )
			{
				continue;
			}
			for ( const auto value : { std::uint64_t{ 0 }, mask( t.bits ),
			          std::uint64_t{ 1 } << ( t.bits - 1 ) } )
			{
				constant_move( result, t, std::to_string( value ), value );
			}
		}
		const auto single = make_scalar( 'f', 32 );
		const auto twice = make_scalar( 'f', 64 );
		const auto word = make_scalar( 'b', 32 );
		const auto wide = make_scalar( 'b', 64 );
		for ( const auto bits :
		    { 0x3f800000ull, 0x7fa00001ull, 0xff800000ull, 0x00000001ull } )
		{
			const auto text = hex_literal( "0f", bits, 8 );
			constant_move( result, single, text, bits );
			constant_move( result, word, text, bits );
		}
		for ( const auto bits : { 0x3ff0000010000000ull, 0x3ff0000030000000ull,
		          0x36a0000000000000ull, 0xb6a0000000000001ull, 0x47effffff0000000ull,
		          0x380ffffff0000000ull, 0x7ff4000000000001ull, 0xfff0000000000000ull } )
		{
			const auto text = hex_literal( "0d", bits, 16 );
			constant_move( result, single, text, single_bits( bits ) );
			constant_move( result, twice, text, bits );
			constant_move( result, wide, text, bits );
		}
		constant_move( result, single, "0.1", single_bits( 0.1 ) );
		constant_move( result, single, "-1.5", single_bits( -1.5 ) );
		constant_move( result, single, "1e40", single_bits( 1e40 ) );
		constant_move( result, single, "1e-46", single_bits( 1e-46 ) );
		constant_move( result, twice, "0.1", std::bit_cast<std::uint64_t>( 0.1 ) );
		constant_move( result, twice, "-0.0", std::bit_cast<std::uint64_t>( -0.0 ) );
		constant_move( result, twice, "1e308", std::bit_cast<std::uint64_t>( 1e308 ) );
		constant_move( result, wide, "-1.5", std::bit_cast<std::uint64_t>( -1.5 ) );
		vector_copy( result, word, "%v, {_,%v.x}", "0a" );
		vector_copy( result, word, "{%v.x,_,%v.x,%v.z}, %v", "cbdd" );
		vector_copy( result, word, "{%v.x,_,%v.x,%v.z}, {%v.y,%v.w,%v.z,_}", "cb0d" );
		vector_copy(
		    result, single, "%v, {1.5,-2.25}", "01", { 0x3fc00000u, 0xc0100000u } );
		vector_copy( result, make_scalar( 'u', 32 ), "%v, {1,2}", "01", { 1, 2 } );
		constant_move( result, wide, "{1,2}", 0x200000001ull );
		constant_move( result, wide, "{0f3f800000,0f40000000}", 0x400000003f800000ull );
		constant_move(
		    result, wide, "{0x1234,0x4567,0x89ab,0xcdef}", 0xcdef89ab45671234ull );
		pack( result, 16, 2 );
		pack( result, 32, 2 );
		pack( result, 32, 4 );
		pack( result, 64, 2 );
		pack( result, 64, 4 );
		unpack( result, 16, 2, "01" );
		unpack( result, 32, 2, "01" );
		unpack( result, 32, 4, "0123" );
		unpack( result, 64, 2, "01" );
		unpack( result, 64, 4, "0123" );
		unpack( result, 16, 2, "_1" );
		unpack( result, 32, 2, "0_" );
		unpack( result, 32, 4, "0__3" );
		unpack( result, 64, 4, "_1_3" );
		unpack( result, 32, 2, "00" );
		unpack( result, 64, 4, "3210" );
		unpack( result, 32, 2, "01", "0x89ABCDEF", 0x89abcdefull );
		unpack( result, 32, 2, "01", "0f3F800000", 0x3f800000ull );
		unpack( result, 64, 2, "01", "1.5", std::bit_cast<std::uint64_t>( 1.5 ) );
		unpack( result, 64, 4, "0123", "0x0123456789ABCDEF", 0x0123456789abcdefull );
		wide_source( result, "%z" );
		wide_source( result, "-1", { mask( 64 ), 0 } );
		wide_source( result, "0x8000000000000000", { 0x8000000000000000ull, 0 } );
		wide_source( result, "0xffffffffffffffffU", { mask( 64 ), 0 } );
		wide_source( result, "{1,2}", { 1, 2 } );
		wide_source( result, "{1,2,3,4}", { 0x200000001ull, 0x400000003ull } );
		const std::array<std::uint64_t, 2> dimensions{
		    block[ 0 ] | ( std::uint64_t{ block[ 1 ] } << 32 ), block[ 2 ] };
		wide_source( result, "%ntid", dimensions );
		wide_source( result, "{%ntid.x,%ntid.y,%ntid.z,%ntid.w}", dimensions );
		wide_move( result, true, 2, "01" );
		wide_move( result, true, 4, "0123" );
		wide_move( result, false, 2, "01" );
		wide_move( result, false, 4, "0123" );
		wide_move( result, false, 2, "_1" );
		wide_move( result, false, 2, "0_" );
		wide_move( result, false, 4, "0__3" );
		wide_move( result, false, 4, "_12_" );
		return result;
	}
}
