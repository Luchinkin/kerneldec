#include "nodes.hh"

#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>

namespace kerneldec::cuda::render
{
	namespace
	{
		std::string typed_constant( ir::width type, std::uint64_t value )
		{
			std::string result( type_name( type ) );
			result += '{';
			result += decimal( value );
			result += type == ir::width::b64 ? "ull}" : "u}";
			return result;
		}

		std::string all_ones( ir::width type )
		{
			const auto bits = ir::bit_count( type );
			return typed_constant( type,
			    bits == 64 ? ~std::uint64_t{} : ( std::uint64_t{ 1 } << bits ) - 1 );
		}

		void begin_helper( ir::width type, std::string_view prefix, std::string_view name,
		    std::string_view parameters, std::string& output )
		{
			output += "\nstatic __device__ inline ";
			output += type_name( type );
			output += ' ';
			output += prefix;
			output += name;
			output += decimal( ir::bit_count( type ) );
			output += '(';
			output += parameters;
			output += ")\n{\n";
		}

		std::string pair_parameters( ir::width type )
		{
			const auto name = type_name( type );
			return std::string( name ) + " a, " + std::string( name ) + " b";
		}

		void write_magnitudes( ir::width type, std::string& output )
		{
			const auto computation = type_name( computation_width( type ) );
			const auto zero = type == ir::width::b64 ? "0ull" : "0u";
			const auto sign_shift = decimal( ir::bit_count( type ) - 1 ) + "u);\n";
			for ( const char operand : { 'a', 'b' } )
			{
				output += "    const ";
				output += computation;
				output += " s";
				output += operand;
				output += " = ";
				output += zero;
				output += " - (";
				output += operand;
				output += " >> ";
				output += sign_shift;
			}
			for ( const char operand : { 'a', 'b' } )
			{
				output += "    const ";
				output += type_name( type );
				output += " m";
				output += operand;
				output += " = static_cast<";
				output += type_name( type );
				output += ">((";
				output += operand;
				output += " ^ s";
				output += operand;
				output += ") - s";
				output += operand;
				output += ");\n";
			}
		}

		void write_unsigned_divide(
		    ir::width type, std::string_view prefix, std::string& output )
		{
			begin_helper( type, prefix, "udiv", pair_parameters( type ), output );
			output += "    return b != 0u ? static_cast<";
			output += type_name( type );
			output += ">(a / b) : ";
			output += all_ones( type );
			output += ";\n}\n";
		}

		void write_unsigned_remainder(
		    ir::width type, std::string_view prefix, std::string& output )
		{
			begin_helper( type, prefix, "urem", pair_parameters( type ), output );
			output += "    return b != 0u ? static_cast<";
			output += type_name( type );
			output += ">(a % b) : a;\n}\n";
		}

		void write_signed_divide(
		    ir::width type, std::string_view prefix, std::string& output )
		{
			begin_helper( type, prefix, "sdiv", pair_parameters( type ), output );
			write_magnitudes( type, output );
			output += "    return b != 0u ? static_cast<";
			output += type_name( type );
			output += ">(((ma / mb) ^ (sa ^ sb)) - (sa ^ sb)) : ";
			output += all_ones( type );
			output += ";\n}\n";
		}

		void write_signed_remainder(
		    ir::width type, std::string_view prefix, std::string& output )
		{
			begin_helper( type, prefix, "srem", pair_parameters( type ), output );
			write_magnitudes( type, output );
			output += "    return b != 0u ? static_cast<";
			output += type_name( type );
			output += ">(((ma % mb) ^ sa) - sa) : a;\n}\n";
		}

		void write_saturate( ir::width type, std::string_view prefix, std::string& output )
		{
			const auto half = std::uint64_t{ 1 } << ( ir::bit_count( type ) - 1 );
			const auto bias = std::uint64_t{ 1 } << 63;
			output += "\nstatic __device__ inline ";
			output += type_name( type );
			output += ' ';
			output += prefix;
			output += "sat_s";
			output += decimal( ir::bit_count( type ) );
			output += "(std::uint64_t x)\n{\n    const std::uint64_t biased = x ^ ";
			output += decimal( bias );
			output += "ull;\n    return biased < ";
			output += decimal( bias - half );
			output += "ull ? ";
			output += typed_constant( type, half );
			output += " : biased > ";
			output += decimal( bias + half - 1 );
			output += "ull ? ";
			output += typed_constant( type, half - 1 );
			output += " : static_cast<";
			output += type_name( type );
			output += ">(x);\n}\n";
		}

		std::string dot_product_name(
		    ir::dot_product_mode mode, bool left_signed, bool right_signed )
		{
			std::string name;
			switch ( mode )
			{
			case ir::dot_product_mode::four_way:
				name = "dp4a_";
				break;
			case ir::dot_product_mode::two_way_low:
				name = "dp2a_lo_";
				break;
			case ir::dot_product_mode::two_way_high:
				name = "dp2a_hi_";
				break;
			}
			name += left_signed ? 's' : 'u';
			name += right_signed ? 's' : 'u';
			return name;
		}

		void write_lane( std::string& output, char name, char source, unsigned bits,
		    bool high_bytes, bool signed_lane )
		{
			output += "        const std::uint32_t ";
			output += name;
			output += " = ";
			if ( signed_lane )
			{
				output += "((";
			}
			output += '(';
			output += source;
			output += " >> (";
			output += decimal( bits );
			output += high_bytes ? "u * (i + 2u))) & " : "u * i)) & ";
			output += decimal( ( std::uint64_t{ 1 } << bits ) - 1 );
			output += 'u';
			if ( signed_lane )
			{
				const auto sign
				    = decimal( std::uint64_t{ 1 } << ( bits - 1 ) ) + 'u';
				output += ") ^ ";
				output += sign;
				output += ") - ";
				output += sign;
			}
			output += ";\n";
		}

		template <ir::dot_product_mode Mode, bool LeftSigned, bool RightSigned>
		void write_dot_product( ir::width, std::string_view prefix, std::string& output )
		{
			const bool four_way = Mode == ir::dot_product_mode::four_way;
			output += "\nstatic __device__ inline std::uint32_t ";
			output += prefix;
			output += dot_product_name( Mode, LeftSigned, RightSigned );
			output += "(std::uint32_t a, std::uint32_t b, std::uint32_t c)\n{\n"
			          "    for (std::uint32_t i = 0u; i < ";
			output += four_way ? "4u" : "2u";
			output += "; ++i)\n    {\n";
			write_lane( output, 'x', 'a', four_way ? 8 : 16, false, LeftSigned );
			write_lane( output, 'y', 'b', 8, Mode == ir::dot_product_mode::two_way_high,
			    RightSigned );
			output += "        c += x * y;\n    }\n    return c;\n}\n";
		}

		helper_writer dot_product_writer( const ir::dot_product& operation )
		{
			using enum ir::dot_product_mode;
			constexpr helper_writer writers[ 3 ][ 2 ][ 2 ]{
			    { { write_dot_product<four_way, false, false>,
			          write_dot_product<four_way, false, true> },
			        { write_dot_product<four_way, true, false>,
			            write_dot_product<four_way, true, true> } },
			    { { write_dot_product<two_way_low, false, false>,
			          write_dot_product<two_way_low, false, true> },
			        { write_dot_product<two_way_low, true, false>,
			            write_dot_product<two_way_low, true, true> } },
			    { { write_dot_product<two_way_high, false, false>,
			          write_dot_product<two_way_high, false, true> },
			        { write_dot_product<two_way_high, true, false>,
			            write_dot_product<two_way_high, true, true> } },
			};
			return writers[ static_cast<unsigned>( operation.mode ) ]
			              [ operation.left_signed ? 1 : 0 ]
			              [ operation.right_signed ? 1 : 0 ];
		}

		template <bool High>
		void write_carryless( ir::width type, std::string_view prefix, std::string& output )
		{
			begin_helper( type, prefix, High ? "clmad_hi" : "clmad_lo",
			    "std::uint64_t a, std::uint64_t b, std::uint64_t c", output );
			output += High ? "    for (std::uint32_t i = 1u; i < 64u; ++i)\n"
			               : "    for (std::uint32_t i = 0u; i < 64u; ++i)\n";
			output += "    {\n        if (((a >> i) & 1ull) != 0ull)\n        {\n";
			output += High ? "            c ^= b >> (64u - i);\n"
			               : "            c ^= b << i;\n";
			output += "        }\n    }\n    return c;\n}\n";
		}

		void helper_call( context& renderer, helper_writer writer, std::string_view name,
		    ir::width type, ir::expression_id left, ir::expression_id right )
		{
			renderer.require_helper( writer, type );
			auto& output = renderer.output();
			output += renderer.prefix();
			output += name;
			output += decimal( ir::bit_count( type ) );
			output += '(';
			renderer.argument( left );
			output += ", ";
			renderer.argument( right );
			output += ')';
		}
	}

	void emit( context& renderer, const ir::add& operation, ir::width type )
	{
		renderer.integer_binary( operation.left, " + ", operation.right, type );
	}

	void emit( context& renderer, const ir::subtract& operation, ir::width type )
	{
		renderer.integer_binary( operation.left, " - ", operation.right, type );
	}

	void emit( context& renderer, const ir::multiply& operation, ir::width type )
	{
		renderer.integer_binary( operation.left, " * ", operation.right, type );
	}

	void emit( context& renderer, const ir::multiply_high& operation, ir::width type )
	{
		auto& output = renderer.output();
		if ( type == ir::width::b64 )
		{
			output += "__umul64hi(";
			renderer.argument( operation.left );
			output += ", ";
			renderer.argument( operation.right );
			output += ')';
			return;
		}
		const auto wide = type == ir::width::b16 ? ir::width::b32 : ir::width::b64;
		renderer.begin_cast( type );
		output += '(';
		renderer.cast( operation.left, wide );
		output += " * ";
		renderer.cast( operation.right, wide );
		output += ") >> ";
		output += decimal( ir::bit_count( type ) );
		output += "u)";
	}

	void emit( context& renderer, const ir::divide& operation, ir::width type )
	{
		if ( operation.signed_operands )
		{
			helper_call( renderer, write_signed_divide, "sdiv", type, operation.left,
			    operation.right );
		}
		else
		{
			helper_call( renderer, write_unsigned_divide, "udiv", type, operation.left,
			    operation.right );
		}
	}

	void emit( context& renderer, const ir::remainder& operation, ir::width type )
	{
		if ( operation.signed_operands )
		{
			helper_call( renderer, write_signed_remainder, "srem", type, operation.left,
			    operation.right );
		}
		else
		{
			helper_call( renderer, write_unsigned_remainder, "urem", type,
			    operation.left, operation.right );
		}
	}

	void emit( context& renderer, const ir::saturate_signed& operation, ir::width type )
	{
		renderer.require_helper( write_saturate, type );
		auto& output = renderer.output();
		output += renderer.prefix();
		output += "sat_s";
		output += decimal( ir::bit_count( type ) );
		output += '(';
		renderer.argument( operation.value );
		output += ')';
	}

	void emit( context& renderer, const ir::dot_product& operation, ir::width type )
	{
		renderer.require_helper( dot_product_writer( operation ), type );
		auto& output = renderer.output();
		output += renderer.prefix();
		output += dot_product_name(
		    operation.mode, operation.left_signed, operation.right_signed );
		output += '(';
		renderer.argument( operation.left );
		output += ", ";
		renderer.argument( operation.right );
		output += ", ";
		renderer.argument( operation.addend );
		output += ')';
	}

	void emit( context& renderer, const ir::carryless_multiply_add& operation, ir::width type )
	{
		const helper_writer writer
		    = operation.high ? &write_carryless<true> : &write_carryless<false>;
		renderer.require_helper( writer, type );
		auto& output = renderer.output();
		output += renderer.prefix();
		output += operation.high ? "clmad_hi" : "clmad_lo";
		output += decimal( ir::bit_count( type ) );
		output += '(';
		renderer.argument( operation.left );
		output += ", ";
		renderer.argument( operation.right );
		output += ", ";
		renderer.argument( operation.addend );
		output += ')';
	}

	void emit( context& renderer, const ir::assign_with_carry& operation )
	{
		auto& output = renderer.output();
		output += "{ const ";
		output += type_name( renderer.at( operation.value ).type );
		output += ' ';
		output += renderer.prefix();
		output += "value = ";
		renderer.argument( operation.value );
		output += "; ";
		renderer.name( 'r', operation.carry.index );
		output += " = ";
		renderer.argument( operation.carry_value );
		output += "; ";
		renderer.name( 'r', operation.destination.index );
		output += " = ";
		output += renderer.prefix();
		output += "value; }";
	}
}
