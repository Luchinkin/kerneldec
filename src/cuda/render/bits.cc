#include "nodes.hh"

#include <array>
#include <charconv>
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
		struct helper_text
		{
			std::string_view type;
			std::string bits;
			std::string_view zero;
			std::string_view one;
		};

		helper_text describe_width( ir::width type )
		{
			const bool wide = type == ir::width::b64;
			return { type_name( type ), decimal( ir::bit_count( type ) ),
			    wide ? "0ull" : "0u", wide ? "1ull" : "1u" };
		}

		void open_helper( std::string& output, std::string_view result,
		    std::string_view prefix, std::string_view name, std::string_view parameters )
		{
			output += "\nstatic __device__ inline ";
			output += result;
			output += ' ';
			output += prefix;
			output += name;
			output += '(';
			output += parameters;
			output += ")\n{\n";
		}

		void call( context& renderer, std::string_view name,
		    std::initializer_list<ir::expression_id> arguments )
		{
			auto& output = renderer.output();
			output += name;
			output += '(';
			bool first = true;
			for ( const auto argument : arguments )
			{
				if ( !first )
				{
					output += ", ";
				}
				first = false;
				renderer.argument( argument );
			}
			output += ')';
		}

		void call_helper( context& renderer, std::string_view name,
		    std::initializer_list<ir::expression_id> arguments )
		{
			renderer.output() += renderer.prefix();
			call( renderer, name, arguments );
		}

		const ir::constant* constant_of( context& renderer, ir::expression_id id )
		{
			return std::get_if<ir::constant>( &renderer.at( id ).operation );
		}

		std::string hexadecimal( std::uint64_t value )
		{
			std::array<char, 16> buffer{};
			const auto result = std::to_chars(
			    buffer.data(), buffer.data() + buffer.size(), value, 16 );
			return "0x" + std::string( buffer.data(), result.ptr );
		}

		void write_count_leading_zeros(
		    ir::width type, std::string_view prefix, std::string& output )
		{
			const bool wide = type == ir::width::b64;
			const auto bits = decimal( ir::bit_count( type ) );
			open_helper( output, "std::uint32_t", prefix, "clz" + bits,
			    std::string( type_name( type ) ) + " x" );
			output += wide
			    ? "    return x > 9223372036854775807ull ? 0u : "
			      "static_cast<std::uint32_t>(__clzll(static_cast<long long>(x)));\n"
			    : "    return x > 2147483647u ? 0u : "
			      "static_cast<std::uint32_t>(__clz(static_cast<int>(x)));\n";
			output += "}\n";
		}

		// Hardware reads the low 8 bits of .b32/.u32/.s32 positions and lengths but the
		// whole 32-bit value for 64-bit forms (only 0..255 is ISA-defined).
		std::string field_parameters( ir::width type )
		{
			return type == ir::width::b64
			    ? ", std::uint32_t start, std::uint32_t size"
			    : ", std::uint32_t position, std::uint32_t length";
		}

		std::string_view field_prologue( ir::width type )
		{
			return type == ir::width::b64
			    ? ""
			    : "    const std::uint32_t start = position & 255u;\n"
			      "    const std::uint32_t size = length & 255u;\n";
		}

		void write_extract_unsigned(
		    ir::width type, std::string_view prefix, std::string& output )
		{
			const auto text = describe_width( type );
			open_helper( output, text.type, prefix, "bfe_u" + text.bits,
			    std::string( text.type ) + " x" + field_parameters( type ) );
			output += field_prologue( type );
			output += "    const ";
			output += text.type;
			output += " field = start < " + text.bits + "u ? x >> start : ";
			output += text.zero;
			output += ";\n    return size < " + text.bits + "u ? field & ((";
			output += text.one;
			output += " << size) - ";
			output += text.one;
			output += ") : field;\n}\n";
		}

		void write_extract_signed(
		    ir::width type, std::string_view prefix, std::string& output )
		{
			const auto text = describe_width( type );
			const auto msb = decimal( ir::bit_count( type ) - 1 ) + "u";
			const auto bits = text.bits + "u";
			open_helper( output, text.type, prefix, "bfe_s" + text.bits,
			    std::string( text.type ) + " x" + field_parameters( type ) );
			output += field_prologue( type );
			output += "    if (size == 0u)\n    {\n        return ";
			output += text.zero;
			output += ";\n    }\n    const std::uint32_t top = start < " + msb
			    + " && size <= " + msb + " - start ? start + size - 1u : " + msb
			    + ";\n    const ";
			output += text.type;
			output += " sign = ";
			output += text.zero;
			output += " - ((x >> top) & ";
			output += text.one;
			output += ");\n    const std::uint32_t count = start < " + bits
			    + " ? top - start + 1u : 0u;\n    const ";
			output += text.type;
			output += " keep = count < " + bits + " ? (";
			output += text.one;
			output += " << count) - ";
			output += text.one;
			output += " : ~";
			output += text.zero;
			output += ";\n    const ";
			output += text.type;
			output += " field = start < " + bits + " ? x >> start : ";
			output += text.zero;
			output += ";\n    return (field & keep) | (sign & ~keep);\n}\n";
		}

		void write_insert( ir::width type, std::string_view prefix, std::string& output )
		{
			const auto text = describe_width( type );
			const auto bits = text.bits + "u";
			open_helper( output, text.type, prefix, "bfi" + text.bits,
			    std::string( text.type ) + " insert, " + std::string( text.type )
			        + " base" + field_parameters( type ) );
			output += field_prologue( type );
			output += "    if (start >= " + bits
			    + ")\n    {\n        return base;\n    }\n    const ";
			output += text.type;
			output += " field = (size < " + bits + " ? (";
			output += text.one;
			output += " << size) - ";
			output += text.one;
			output += " : ~";
			output += text.zero;
			output += ") << start;\n    return (base & ~field) | ((insert << start) & "
			          "field);\n}\n";
		}

		void write_permute( ir::width, std::string_view prefix, std::string& output )
		{
			open_helper( output, "std::uint32_t", prefix, "prmt",
			    "std::uint32_t low, std::uint32_t high, std::uint32_t selector" );
			output
			    += "    const std::uint32_t copied = __byte_perm(low, high, selector & "
			       "0x7777u);\n"
			       "    std::uint32_t result = 0u;\n"
			       "    for (std::uint32_t byte = 0u; byte < 32u; byte += 8u)\n    {\n"
			       "        const std::uint32_t value = (copied >> byte) & 255u;\n"
			       "        const bool replicate = ((selector >> (byte / 2u)) & 8u) != "
			       "0u;\n"
			       "        result |= (replicate ? (0u - (value >> 7u)) & 255u : "
			       "value) << "
			       "byte;\n"
			       "    }\n    return result;\n}\n";
		}

		void write_find_nth_set( ir::width, std::string_view prefix, std::string& output )
		{
			open_helper( output, "std::uint32_t", prefix, "fns",
			    "std::uint32_t mask, std::uint32_t base, std::uint32_t offset" );
			output
			    += "    return __fns(mask, base, offset > 2147483647u ? "
			       "-static_cast<int>(~offset) - 1 : static_cast<int>(offset));\n}\n";
		}

		template <bool Clamp, bool Signed>
		void write_sign_zero_extend(
		    ir::width, std::string_view prefix, std::string& output )
		{
			std::string name = "szext_";
			name += Clamp ? "clamp_" : "wrap_";
			name += Signed ? "s32" : "u32";
			open_helper( output, "std::uint32_t", prefix, name,
			    "std::uint32_t x, std::uint32_t size" );
			if constexpr ( Clamp )
			{
				output += "    if (size >= 32u)\n    {\n        return x;\n    }\n";
			}
			output += "    const std::uint32_t mask = ~0u << (size & 31u);\n";
			if constexpr ( Signed )
			{
				output += "    const std::uint32_t sign = (size & 31u) != 0u ? 0u "
				          "- ((x >> "
				          "((size & 31u) - 1u)) & 1u) : 0u;\n"
				          "    return (x & ~mask) | (sign & mask);\n}\n";
			}
			else
			{
				output += "    return x & ~mask;\n}\n";
			}
		}

		template <bool Clamp>
		void write_bit_mask( ir::width, std::string_view prefix, std::string& output )
		{
			open_helper( output, "std::uint32_t", prefix,
			    Clamp ? "bmsk_clamp" : "bmsk_wrap",
			    "std::uint32_t position, std::uint32_t size" );
			if constexpr ( Clamp )
			{
				output += "    if (position >= 32u)\n    {\n        return 0u;\n   "
				          " }\n"
				          "    const std::uint32_t end = position + (size & 31u);\n"
				          "    return (~0u << position) & (end < 32u && size < 32u "
				          "? ~(~0u << "
				          "end) : ~0u);\n}\n";
			}
			else
			{
				output += "    const std::uint32_t start = position & 31u;\n"
				          "    const std::uint32_t end = start + (size & 31u);\n"
				          "    return (~0u << start) & (end < 32u ? ~(~0u << end) "
				          ": ~0u);\n}\n";
			}
		}

		std::uint64_t permute_table( ir::permute_mode mode )
		{
			switch ( mode )
			{
			case ir::permute_mode::forward_four_extract:
				return 0x6543'5432'4321'3210ull;
			case ir::permute_mode::backward_four_extract:
				return 0x0123'7012'6701'5670ull;
			case ir::permute_mode::replicate_eight:
				return 0x3333'2222'1111'0000ull;
			case ir::permute_mode::edge_clamp_left:
				return 0x3333'3222'3211'3210ull;
			case ir::permute_mode::edge_clamp_right:
				return 0x3210'2210'1110'0000ull;
			case ir::permute_mode::replicate_sixteen:
				return 0x3232'1010'3232'1010ull;
			case ir::permute_mode::generic:
				break;
			}
			std::unreachable();
		}

		void permute_arguments( context& renderer, const ir::byte_permute& operation )
		{
			auto& output = renderer.output();
			output += "__byte_perm(";
			renderer.argument( operation.low );
			output += ", ";
			renderer.argument( operation.high );
			output += ", ";
		}
	}

	void emit( context& renderer, const ir::population_count& operation, ir::width )
	{
		const bool wide = renderer.at( operation.value ).type == ir::width::b64;
		renderer.begin_cast( ir::width::b32 );
		call( renderer, wide ? "__popcll" : "__popc", { operation.value } );
		renderer.output() += ')';
	}

	void emit( context& renderer, const ir::count_leading_zeros& operation, ir::width )
	{
		const auto type = renderer.at( operation.value ).type;
		renderer.require_helper( write_count_leading_zeros, type );
		call_helper(
		    renderer, "clz" + decimal( ir::bit_count( type ) ), { operation.value } );
	}

	void emit( context& renderer, const ir::bit_reverse& operation, ir::width type )
	{
		if ( type == ir::width::b64 )
		{
			renderer.begin_cast( type );
			call( renderer, "__brevll", { operation.value } );
			renderer.output() += ')';
			return;
		}
		call( renderer, "__brev", { operation.value } );
	}

	void emit( context& renderer, const ir::bit_field_extract& operation, ir::width type )
	{
		renderer.require_helper(
		    operation.sign_extend ? write_extract_signed : write_extract_unsigned, type );
		call_helper( renderer,
		    ( operation.sign_extend ? "bfe_s" : "bfe_u" )
		        + decimal( ir::bit_count( type ) ),
		    { operation.value, operation.position, operation.length } );
	}

	void emit( context& renderer, const ir::bit_field_insert& operation, ir::width type )
	{
		renderer.require_helper( write_insert, type );
		call_helper( renderer, "bfi" + decimal( ir::bit_count( type ) ),
		    { operation.insert, operation.base, operation.position, operation.length } );
	}

	void emit( context& renderer, const ir::byte_permute& operation, ir::width )
	{
		auto& output = renderer.output();
		const auto* selector = constant_of( renderer, operation.selector );
		if ( operation.mode == ir::permute_mode::generic )
		{
			if ( selector && ( selector->value & 0x8888u ) == 0 )
			{
				permute_arguments( renderer, operation );
				output += hexadecimal( selector->value );
				output += "u)";
				return;
			}
			renderer.require_helper( write_permute, ir::width::b32 );
			call_helper( renderer, "prmt",
			    { operation.low, operation.high, operation.selector } );
			return;
		}
		const auto table = permute_table( operation.mode );
		permute_arguments( renderer, operation );
		if ( selector )
		{
			output += hexadecimal(
			    ( table >> ( ( selector->value & 3u ) * 16u ) ) & 0xffffu );
			output += "u)";
			return;
		}
		output += "static_cast<std::uint32_t>(";
		output += hexadecimal( table );
		output += "ull >> ((";
		renderer.operand( operation.selector );
		output += " & 3u) * 16u)) & 0xffffu)";
	}

	void emit( context& renderer, const ir::find_nth_set& operation, ir::width )
	{
		const auto* offset = constant_of( renderer, operation.offset );
		if ( !offset )
		{
			renderer.require_helper( write_find_nth_set, ir::width::b32 );
			call_helper(
			    renderer, "fns", { operation.mask, operation.base, operation.offset } );
			return;
		}
		auto& output = renderer.output();
		output += "__fns(";
		renderer.argument( operation.mask );
		output += ", ";
		renderer.argument( operation.base );
		output += ", ";
		if ( offset->value <= 0x7fffffffu )
		{
			output += decimal( offset->value );
		}
		else if ( offset->value == 0x80000000u )
		{
			output += "-2147483647 - 1";
		}
		else
		{
			output += '-';
			output += decimal( 0x1'0000'0000ull - offset->value );
		}
		output += ')';
	}

	void emit( context& renderer, const ir::sign_zero_extend& operation, ir::width )
	{
		constexpr std::array<std::array<helper_writer, 2>, 2> writers{ {
		    { write_sign_zero_extend<false, false>, write_sign_zero_extend<false, true> },
		    { write_sign_zero_extend<true, false>, write_sign_zero_extend<true, true> },
		} };
		renderer.require_helper(
		    writers[ operation.clamp ][ operation.sign_extend ], ir::width::b32 );
		std::string name = "szext_";
		name += operation.clamp ? "clamp_" : "wrap_";
		name += operation.sign_extend ? "s32" : "u32";
		call_helper( renderer, name, { operation.value, operation.size } );
	}

	void emit( context& renderer, const ir::bit_mask& operation, ir::width )
	{
		renderer.require_helper(
		    operation.clamp ? write_bit_mask<true> : write_bit_mask<false>,
		    ir::width::b32 );
		call_helper( renderer, operation.clamp ? "bmsk_clamp" : "bmsk_wrap",
		    { operation.start, operation.size } );
	}
}
