#include "nodes.hh"

#include <array>
#include <charconv>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

namespace kerneldec::cuda::render
{
	namespace
	{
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

		void write_helper( std::string& output, std::string_view result,
		    std::string_view prefix, std::string_view name, std::string_view parameters,
		    std::string_view body )
		{
			open_helper( output, result, prefix, name, parameters );
			output += body;
			output += "}\n";
		}

		std::string hexadecimal( std::uint64_t value )
		{
			std::array<char, 16> buffer{};
			const auto result = std::to_chars(
			    buffer.data(), buffer.data() + buffer.size(), value, 16 );
			return "0x" + std::string( buffer.data(), result.ptr ) + 'u';
		}

		template <bool Signed, unsigned Bits>
		void write_part( ir::width, std::string_view prefix, std::string& output )
		{
			const auto bits = decimal( Bits );
			const auto mask = decimal( ( std::uint64_t{ 1 } << Bits ) - 1 );
			const auto sign = decimal( std::uint64_t{ 1 } << ( Bits - 1 ) );
			const auto name = std::string( "video_" ) + ( Signed ? 's' : 'u' ) + bits;
			if constexpr ( Bits == 32 )
			{
				write_helper( output, "std::int64_t", prefix, name,
				    "std::uint32_t x",
				    Signed
				        ? "    return static_cast<std::int64_t>(x ^ 2147483648u) - "
				          "2147483648ll;\n"
				        : "    return static_cast<std::int64_t>(x);\n" );
				return;
			}
			const auto field = "((x >> (" + bits + "u * index)) & " + mask + "u)";
			write_helper( output, "std::int64_t", prefix, name,
			    "std::uint32_t x, std::uint32_t index",
			    Signed ? "    return static_cast<std::int64_t>(" + field + " ^ " + sign
			            + "u) - " + sign + ";\n"
			           : "    return static_cast<std::int64_t>(" + field + ");\n" );
		}

		constexpr std::string_view wide_pair = "std::int64_t x, std::int64_t y";

		void write_absolute_difference(
		    ir::width, std::string_view prefix, std::string& output )
		{
			write_helper( output, "std::int64_t", prefix, "video_absdiff", wide_pair,
			    "    return x < y ? y - x : x - y;\n" );
		}

		void write_minimum( ir::width, std::string_view prefix, std::string& output )
		{
			write_helper( output, "std::int64_t", prefix, "video_min", wide_pair,
			    "    return y < x ? y : x;\n" );
		}

		void write_maximum( ir::width, std::string_view prefix, std::string& output )
		{
			write_helper( output, "std::int64_t", prefix, "video_max", wide_pair,
			    "    return x < y ? y : x;\n" );
		}

		void write_unsigned_minimum(
		    ir::width, std::string_view prefix, std::string& output )
		{
			write_helper( output, "std::int64_t", prefix, "video_umin", wide_pair,
			    "    return static_cast<std::uint64_t>(y) < "
			    "static_cast<std::uint64_t>(x) ? "
			    "y : x;\n" );
		}

		void write_unsigned_maximum(
		    ir::width, std::string_view prefix, std::string& output )
		{
			write_helper( output, "std::int64_t", prefix, "video_umax", wide_pair,
			    "    return static_cast<std::uint64_t>(x) < "
			    "static_cast<std::uint64_t>(y) ? "
			    "y : x;\n" );
		}

		void write_shift_left( ir::width, std::string_view prefix, std::string& output )
		{
			write_helper( output, "std::int64_t", prefix, "video_shl",
			    "std::int64_t x, std::uint32_t n",
			    "    const std::uint64_t bits = static_cast<std::uint64_t>(x) << n;\n"
			    "    return bits >> 63 != 0u ? -static_cast<std::int64_t>(~bits) - 1 : "
			    "static_cast<std::int64_t>(bits);\n" );
		}

		void write_shift_right( ir::width, std::string_view prefix, std::string& output )
		{
			write_helper( output, "std::int64_t", prefix, "video_shr",
			    "std::int64_t x, std::uint32_t n",
			    "    return x < 0 ? ~(~x >> n) : x >> n;\n" );
		}

		void write_clamp_shift( ir::width, std::string_view prefix, std::string& output )
		{
			write_helper( output, "std::uint32_t", prefix, "video_clamp_shift",
			    "std::int64_t amount",
			    "    return amount > 32 ? 32u : "
			    "static_cast<std::uint32_t>(amount);\n" );
		}

		void write_clamp( ir::width, std::string_view prefix, std::string& output )
		{
			write_helper( output, "std::int64_t", prefix, "video_clamp",
			    "std::int64_t x, std::int64_t low, std::int64_t high",
			    "    return x < low ? low : (high < x ? high : x);\n" );
		}

		void write_limit( ir::width, std::string_view prefix, std::string& output )
		{
			write_helper( output, "std::int64_t", prefix, "video_limit",
			    "std::int64_t x, std::int64_t high",
			    "    return x < 0 || high < x ? high : x;\n" );
		}

		void write_wrap34( ir::width, std::string_view prefix, std::string& output )
		{
			write_helper( output, "std::int64_t", prefix, "video_wrap34",
			    "std::int64_t x",
			    "    const std::uint64_t bits = static_cast<std::uint64_t>(x) & "
			    "17179869183ull;\n"
			    "    return bits > 8589934591ull ? static_cast<std::int64_t>(bits) - "
			    "17179869184ll : static_cast<std::int64_t>(bits);\n" );
		}

		void write_unsigned33( ir::width, std::string_view prefix, std::string& output )
		{
			write_helper( output, "std::int64_t", prefix, "video_u33",
			    "std::uint32_t x",
			    "    return static_cast<std::int64_t>(x) + (x > 2147483647u ? "
			    "4294967296ll : "
			    "0ll);\n" );
		}

		template <unsigned Bits>
		void write_insert( ir::width, std::string_view prefix, std::string& output )
		{
			const auto bits = decimal( Bits );
			const auto mask = decimal( ( std::uint64_t{ 1 } << Bits ) - 1 ) + 'u';
			write_helper( output, "std::uint32_t", prefix, "video_insert" + bits,
			    "std::int64_t x, std::uint32_t c, std::uint32_t index",
			    "    const std::uint32_t shift = " + bits
			        + "u * index;\n    return (c & ~(" + mask
			        + " << shift)) | ((static_cast<std::uint32_t>(x) & " + mask
			        + ") << shift);\n" );
		}

		class scalar_writer
		{
		public:
			explicit scalar_writer( context& renderer )
			    : renderer_( renderer )
			    , output_( renderer.output() )
			{
			}

			void helper( helper_writer writer, std::string_view name )
			{
				renderer_.require_helper( writer, ir::width::b64 );
				output_ += renderer_.prefix();
				output_ += name;
				output_ += '(';
			}

			void text( std::string_view value )
			{
				output_ += value;
			}

			void value( ir::expression_id id )
			{
				renderer_.expression( id );
			}

			void part( ir::video_part selected, bool is_signed, ir::expression_id id )
			{
				const auto index = static_cast<unsigned>( selected );
				if ( selected == ir::video_part::word )
				{
					helper( is_signed ? write_part<true, 32>
					                  : write_part<false, 32>,
					    is_signed ? "video_s32" : "video_u32" );
					renderer_.argument( id );
					text( ")" );
					return;
				}
				const bool byte = index < 4;
				helper( byte
				        ? (is_signed ? write_part<true, 8> : write_part<false, 8>)
				        : (is_signed ? write_part<true, 16>
				                     : write_part<false, 16>),
				    byte ? ( is_signed ? "video_s8" : "video_u8" )
				         : ( is_signed ? "video_s16" : "video_u16" ) );
				renderer_.argument( id );
				text( ", " + decimal( byte ? index : index - 4 ) + "u)" );
			}

			void signed_word( ir::expression_id id )
			{
				part( ir::video_part::word, true, id );
			}

		private:
			context& renderer_;
			std::string& output_;
		};

		std::string_view relation_symbol( ir::comparison relation )
		{
			switch ( relation )
			{
			case ir::comparison::eq:
				return " == ";
			case ir::comparison::ne:
				return " != ";
			case ir::comparison::slt:
				return " < ";
			case ir::comparison::sle:
				return " <= ";
			case ir::comparison::sgt:
				return " > ";
			case ir::comparison::sge:
				return " >= ";
			default:
				break;
			}
			std::unreachable();
		}

		void scalar_primary( scalar_writer& out, const ir::video_scalar& operation )
		{
			const auto left = [ & ]
			{ out.part( operation.left_part, operation.left_signed, operation.left ); };
			const auto right = [ & ]
			{
				out.part(
				    operation.right_part, operation.right_signed, operation.right );
			};
			const auto pair = [ & ]
			{
				left();
				out.text( ", " );
				right();
				out.text( ")" );
			};
			switch ( operation.operation )
			{
			case ir::video_operation::add:
			case ir::video_operation::subtract:
				out.text( "(" );
				left();
				out.text( operation.operation == ir::video_operation::add ? " + "
				                                                          : " - " );
				right();
				out.text( ")" );
				return;
			case ir::video_operation::absolute_difference:
				out.helper( write_absolute_difference, "video_absdiff" );
				pair();
				return;
			case ir::video_operation::minimum:
				out.helper( write_minimum, "video_min" );
				pair();
				return;
			case ir::video_operation::maximum:
				out.helper( write_maximum, "video_max" );
				pair();
				return;
			case ir::video_operation::shift_left:
			case ir::video_operation::shift_right:
				if ( operation.operation == ir::video_operation::shift_left )
				{
					out.helper( write_shift_left, "video_shl" );
				}
				else
				{
					out.helper( write_shift_right, "video_shr" );
				}
				left();
				out.text( ", " );
				if ( operation.clamp_shift )
				{
					out.helper( write_clamp_shift, "video_clamp_shift" );
					right();
					out.text( "))" );
				}
				else
				{
					out.text( "static_cast<std::uint32_t>(" );
					right();
					out.text( ") & 31u)" );
				}
				return;
			case ir::video_operation::compare:
				out.text( "static_cast<std::int64_t>(" );
				left();
				out.text( relation_symbol( operation.relation ) );
				right();
				out.text( ")" );
				return;
			case ir::video_operation::average:
				break;
			}
			std::unreachable();
		}

		std::string_view word_low( bool is_signed )
		{
			return is_signed ? "-2147483648ll" : "0ll";
		}

		std::string_view word_high( bool is_signed )
		{
			return is_signed ? "2147483647ll" : "4294967295ll";
		}

		// The saturated intermediate before merging or the secondary operation.
		void scalar_saturated( scalar_writer& out, const ir::video_scalar& operation )
		{
			const bool shift = operation.operation == ir::video_operation::shift_left
			    || operation.operation == ir::video_operation::shift_right;
			const bool merge = operation.destination_part != ir::video_part::word;
			const bool is_signed = operation.destination_signed;
			if ( !operation.saturate )
			{
				scalar_primary( out, operation );
				return;
			}
			if ( shift )
			{
				out.helper( write_clamp, "video_clamp" );
				out.helper( write_wrap34, "video_wrap34" );
				scalar_primary( out, operation );
				out.text( std::string( "), " )
				    + std::string( word_low( is_signed ) ) + ", "
				    + std::string( word_high( is_signed ) ) + ")" );
				return;
			}
			if ( merge )
			{
				const bool byte
				    = static_cast<unsigned>( operation.destination_part ) < 4;
				out.helper( write_limit, "video_limit" );
				scalar_primary( out, operation );
				out.text( byte ? ( is_signed ? ", 127ll)" : ", 255ll)" )
				               : ( is_signed ? ", 32767ll)" : ", 65535ll)" ) );
				return;
			}
			if ( is_signed )
			{
				out.helper( write_clamp, "video_clamp" );
				scalar_primary( out, operation );
				out.text( ", -2147483648ll, 2147483647ll)" );
				return;
			}
			out.helper( write_maximum, "video_max" );
			scalar_primary( out, operation );
			out.text( ", 0ll)" );
		}
	}

	void emit( context& renderer, const ir::video_scalar& operation, ir::width )
	{
		scalar_writer out( renderer );
		if ( operation.destination_part != ir::video_part::word )
		{
			const auto index = static_cast<unsigned>( operation.destination_part );
			const bool byte = index < 4;
			out.helper( byte ? write_insert<8> : write_insert<16>,
			    byte ? "video_insert8" : "video_insert16" );
			scalar_saturated( out, operation );
			out.text( ", " );
			out.value( *operation.addend );
			out.text( ", " + decimal( byte ? index : index - 4 ) + "u)" );
			return;
		}
		switch ( operation.secondary )
		{
		case ir::video_secondary::none:
			out.text( "static_cast<std::uint32_t>(" );
			scalar_saturated( out, operation );
			out.text( ")" );
			return;
		case ir::video_secondary::add:
			out.text( "(static_cast<std::uint32_t>(" );
			scalar_saturated( out, operation );
			out.text( ") + " );
			out.value( *operation.addend );
			out.text( ")" );
			return;
		case ir::video_secondary::minimum:
		case ir::video_secondary::maximum:
			break;
		}
		const bool minimum = operation.secondary == ir::video_secondary::minimum;
		const bool shift = operation.operation == ir::video_operation::shift_left
		    || operation.operation == ir::video_operation::shift_right;
		const bool low_word = operation.operation == ir::video_operation::add
		    || operation.operation == ir::video_operation::subtract
		    || ( shift && operation.saturate );
		const bool is_signed = operation.destination_signed;
		out.text( "static_cast<std::uint32_t>(" );
		if ( is_signed || low_word )
		{
			out.helper( minimum ? write_minimum : write_maximum,
			    minimum ? "video_min" : "video_max" );
		}
		else
		{
			out.helper( minimum ? write_unsigned_minimum : write_unsigned_maximum,
			    minimum ? "video_umin" : "video_umax" );
		}
		if ( low_word )
		{
			if ( is_signed )
			{
				out.helper( write_part<true, 32>, "video_s32" );
			}
			else
			{
				out.helper( write_unsigned33, "video_u33" );
			}
			out.text( "static_cast<std::uint32_t>(" );
			scalar_saturated( out, operation );
			out.text( "))" );
		}
		else
		{
			scalar_saturated( out, operation );
		}
		out.text( ", " );
		out.part( ir::video_part::word, is_signed, *operation.addend );
		out.text( "))" );
	}

	void emit( context& renderer, const ir::video_multiply_add& operation, ir::width )
	{
		scalar_writer out( renderer );
		const auto product = [ & ]
		{
			out.part( operation.left_part, operation.left_signed, operation.left );
			out.text( " * " );
			out.part( operation.right_part, operation.right_signed, operation.right );
		};
		const auto sum = [ & ]
		{
			out.text( "(" );
			if ( operation.negate_product )
			{
				out.signed_word( operation.addend );
				out.text( " - " );
				product();
			}
			else
			{
				product();
				out.text( operation.negate_addend ? " - " : " + " );
				out.signed_word( operation.addend );
				if ( operation.plus_one )
				{
					out.text( " + 1" );
				}
			}
			out.text( ")" );
		};
		const auto scaled = [ & ]
		{
			if ( operation.shift == 0 )
			{
				sum();
				return;
			}
			out.helper( write_shift_right, "video_shr" );
			sum();
			out.text( ", " + decimal( operation.shift ) + "u)" );
		};
		out.text( "static_cast<std::uint32_t>(" );
		if ( !operation.saturate )
		{
			scaled();
		}
		else if ( !operation.signed_result && operation.shift != 0 )
		{
			// The shifted sum is read as a 64-bit unsigned value: negative sums saturate high.
			out.helper( write_limit, "video_limit" );
			scaled();
			out.text( ", 4294967295ll)" );
		}
		else
		{
			out.helper( write_clamp, "video_clamp" );
			scaled();
			out.text( std::string( ", " )
			    + std::string( word_low( operation.signed_result ) ) + ", "
			    + std::string( word_high( operation.signed_result ) ) + ")" );
		}
		out.text( ")" );
	}

	namespace
	{
		using simd_operation = ir::video_operation;

		std::string_view simd_name( simd_operation operation )
		{
			switch ( operation )
			{
			case simd_operation::add:
				return "vadd";
			case simd_operation::subtract:
				return "vsub";
			case simd_operation::average:
				return "vavrg";
			case simd_operation::absolute_difference:
				return "vabsdiff";
			case simd_operation::minimum:
				return "vmin";
			case simd_operation::maximum:
				return "vmax";
			case simd_operation::compare:
				return "vset";
			case simd_operation::shift_left:
			case simd_operation::shift_right:
				break;
			}
			std::unreachable();
		}

		std::string_view lane_expression( simd_operation operation )
		{
			switch ( operation )
			{
			case simd_operation::add:
				return "u + v";
			case simd_operation::subtract:
				return "u - v";
			case simd_operation::average:
				return "u + v >= 0 ? (u + v + 1) >> 1 : -((1 - u - v) >> 1)";
			case simd_operation::absolute_difference:
				return "u < v ? v - u : u - v";
			case simd_operation::minimum:
				return "v < u ? v : u";
			case simd_operation::maximum:
				return "u < v ? v : u";
			case simd_operation::compare:
			case simd_operation::shift_left:
			case simd_operation::shift_right:
				break;
			}
			std::unreachable();
		}

		std::string_view relation_name( ir::comparison relation )
		{
			switch ( relation )
			{
			case ir::comparison::eq:
				return "eq";
			case ir::comparison::ne:
				return "ne";
			case ir::comparison::slt:
				return "lt";
			case ir::comparison::sle:
				return "le";
			case ir::comparison::sgt:
				return "gt";
			case ir::comparison::sge:
				return "ge";
			default:
				break;
			}
			std::unreachable();
		}

		template <unsigned Lanes>
		void write_lane( ir::width, std::string_view prefix, std::string& output )
		{
			const unsigned bits = 32 / Lanes;
			const auto width = decimal( bits );
			const auto sign = decimal( std::uint64_t{ 1 } << ( bits - 1 ) );
			write_helper( output, "std::int32_t", prefix, "video_lane" + width,
			    "std::uint32_t x, std::uint32_t lane, bool is_signed",
			    "    const std::uint32_t v = (x >> (" + width + "u * lane)) & "
			        + decimal( ( std::uint64_t{ 1 } << bits ) - 1 )
			        + "u;\n    return is_signed ? static_cast<std::int32_t>(v ^ " + sign
			        + "u) - " + sign + " : static_cast<std::int32_t>(v);\n" );
		}

		void open_lanes( std::string& output, std::string_view prefix, unsigned lanes,
		    std::string_view name, std::string_view parameters, std::string_view initial )
		{
			const auto width = decimal( 32 / lanes );
			open_helper( output, "std::uint32_t", prefix, name,
			    "std::uint32_t x, std::uint32_t y, bool x_signed, bool y_signed"
			        + std::string( parameters ) );
			output += "    std::uint32_t result = ";
			output += initial;
			output += ";\n    for (std::uint32_t i = 0u; i < " + decimal( lanes )
			    + "u; ++i)\n    {\n";
			output += "        const std::int32_t u = " + std::string( prefix )
			    + "video_lane" + width + "(x, i, x_signed);\n";
			output += "        const std::int32_t v = " + std::string( prefix )
			    + "video_lane" + width + "(y, i, y_signed);\n";
		}

		std::string lane_value( simd_operation operation, ir::comparison relation )
		{
			if ( operation == simd_operation::compare )
			{
				return "u" + std::string( relation_symbol( relation ) )
				    + "v ? 1 : 0";
			}
			return std::string( lane_expression( operation ) );
		}

		template <simd_operation Operation, ir::comparison Relation, unsigned Lanes>
		void write_simd( ir::width, std::string_view prefix, std::string& output )
		{
			const unsigned bits = 32 / Lanes;
			const auto width = decimal( bits );
			const auto mask = decimal( ( std::uint64_t{ 1 } << bits ) - 1 );
			const auto high = decimal( ( std::uint64_t{ 1 } << ( bits - 1 ) ) - 1 );
			const bool compare = Operation == simd_operation::compare;
			auto name = std::string( simd_name( Operation ) ) + decimal( Lanes );
			if ( compare )
			{
				name += '_';
				name += relation_name( Relation );
			}
			open_lanes( output, prefix, Lanes, name,
			    compare ? "" : ", bool saturate, bool signed_result", "0u" );
			output += "        std::int32_t t = " + lane_value( Operation, Relation )
			    + ";\n";
			if ( !compare )
			{
				output += "        if (saturate)\n        {\n            t = "
				          "signed_result ? "
				          "(t < -"
				    + high + " - 1 ? -" + high + " - 1 : (t > " + high + " ? "
				    + high + " : t)) : (t < 0 ? 0 : (t > " + mask + " ? " + mask
				    + " : t));\n        }\n";
			}
			output += "        result |= (static_cast<std::uint32_t>(t) & " + mask
			    + "u) << (" + width + "u * i);\n    }\n    return result;\n}\n";
		}

		template <simd_operation Operation, ir::comparison Relation, unsigned Lanes>
		void write_simd_sum( ir::width, std::string_view prefix, std::string& output )
		{
			auto name = std::string( simd_name( Operation ) ) + decimal( Lanes );
			if ( Operation == simd_operation::compare )
			{
				name += '_';
				name += relation_name( Relation );
			}
			open_lanes(
			    output, prefix, Lanes, name + "_sum", ", std::uint32_t mask", "0u" );
			output += "        if (((mask >> i) & 1u) != 0u)\n        {\n"
			          "            result += static_cast<std::uint32_t>("
			    + lane_value( Operation, Relation )
			    + ");\n        }\n    }\n    return result;\n}\n";
		}

		template <bool Sum, unsigned Lanes>
		helper_writer simd_writer( const ir::video_simd& operation )
		{
			using enum simd_operation;
			using relation = ir::comparison;
			constexpr auto pick = []<simd_operation Operation, relation Relation>()
			{
				if constexpr ( Sum )
				{
					return write_simd_sum<Operation, Relation, Lanes>;
				}
				else
				{
					return write_simd<Operation, Relation, Lanes>;
				}
			};
			switch ( operation.operation )
			{
			case add:
				return pick.template operator()<add, relation::eq>();
			case subtract:
				return pick.template operator()<subtract, relation::eq>();
			case average:
				return pick.template operator()<average, relation::eq>();
			case absolute_difference:
				return pick
				    .template operator()<absolute_difference, relation::eq>();
			case minimum:
				return pick.template operator()<minimum, relation::eq>();
			case maximum:
				return pick.template operator()<maximum, relation::eq>();
			case compare:
				break;
			case shift_left:
			case shift_right:
				std::unreachable();
			}
			switch ( operation.relation )
			{
			case relation::eq:
				return pick.template operator()<compare, relation::eq>();
			case relation::ne:
				return pick.template operator()<compare, relation::ne>();
			case relation::slt:
				return pick.template operator()<compare, relation::slt>();
			case relation::sle:
				return pick.template operator()<compare, relation::sle>();
			case relation::sgt:
				return pick.template operator()<compare, relation::sgt>();
			case relation::sge:
				return pick.template operator()<compare, relation::sge>();
			default:
				break;
			}
			std::unreachable();
		}

		std::string intrinsic( const ir::video_simd& operation )
		{
			const bool same = operation.left_signed == operation.right_signed;
			const bool is_signed = operation.left_signed;
			const auto lanes = decimal( operation.lanes );
			const auto sign = std::string( is_signed ? "s" : "u" );
			const bool kept
			    = !operation.saturate || operation.destination_signed == is_signed;
			switch ( operation.operation )
			{
			case simd_operation::add:
			case simd_operation::subtract:
			{
				const auto base = std::string(
				    operation.operation == simd_operation::add ? "__vadd"
				                                               : "__vsub" );
				if ( !operation.saturate )
				{
					return base + lanes;
				}
				if ( same && operation.destination_signed == is_signed )
				{
					return base + ( is_signed ? "ss" : "us" ) + lanes;
				}
				return {};
			}
			case simd_operation::average:
				return same && kept ? "__vavg" + sign + lanes : std::string();
			case simd_operation::absolute_difference:
				return same
				        && ( !operation.saturate || !operation.destination_signed )
				    ? "__vabsdiff" + sign + lanes
				    : std::string();
			case simd_operation::minimum:
				return same && kept ? "__vmin" + sign + lanes : std::string();
			case simd_operation::maximum:
				return same && kept ? "__vmax" + sign + lanes : std::string();
			case simd_operation::compare:
			{
				if ( !same )
				{
					return {};
				}
				const auto relation = relation_name( operation.relation );
				const bool equality = operation.relation == ir::comparison::eq
				    || operation.relation == ir::comparison::ne;
				return "__vset" + std::string( relation ) + ( equality ? "" : sign )
				    + lanes;
			}
			case simd_operation::shift_left:
			case simd_operation::shift_right:
				break;
			}
			std::unreachable();
		}

		void simd_source( context& renderer, const ir::video_simd& operation,
		    std::uint16_t select, std::uint16_t identity, ir::expression_id value )
		{
			if ( select == identity )
			{
				renderer.argument( value );
				return;
			}
			auto& output = renderer.output();
			output += "__byte_perm(";
			renderer.argument( operation.left );
			output += ", ";
			renderer.argument( operation.right );
			output += ", " + hexadecimal( select ) + ")";
		}

		void simd_call( context& renderer, const ir::video_simd& operation,
		    std::string_view name, bool helper, std::string_view tail )
		{
			auto& output = renderer.output();
			if ( helper )
			{
				output += renderer.prefix();
			}
			output += name;
			output += '(';
			simd_source(
			    renderer, operation, operation.left_select, 0x3210, operation.left );
			output += ", ";
			simd_source(
			    renderer, operation, operation.right_select, 0x7654, operation.right );
			if ( helper )
			{
				output += operation.left_signed ? ", true" : ", false";
				output += operation.right_signed ? ", true" : ", false";
			}
			output += tail;
			output += ')';
		}

		void require_simd(
		    context& renderer, const ir::video_simd& operation, helper_writer writer )
		{
			renderer.require_helper(
			    operation.lanes == 2 ? write_lane<2> : write_lane<4>, ir::width::b32 );
			renderer.require_helper( writer, ir::width::b32 );
		}

		std::string simd_helper_name( const ir::video_simd& operation )
		{
			auto name = std::string( simd_name( operation.operation ) )
			    + decimal( operation.lanes );
			if ( operation.operation == simd_operation::compare )
			{
				name += '_';
				name += relation_name( operation.relation );
			}
			return name;
		}
	}

	void emit( context& renderer, const ir::video_simd& operation, ir::width )
	{
		auto& output = renderer.output();
		const auto full = static_cast<std::uint8_t>( ( 1u << operation.lanes ) - 1u );
		const auto name = simd_helper_name( operation );
		if ( operation.accumulate )
		{
			output += '(';
			renderer.expression( operation.addend );
			output += " + ";
			if ( operation.operation == simd_operation::absolute_difference
			    && operation.left_signed == operation.right_signed
			    && operation.mask == full )
			{
				simd_call( renderer, operation,
				    std::string( operation.left_signed ? "__vsads" : "__vsadu" )
				        + decimal( operation.lanes ),
				    false, "" );
			}
			else
			{
				require_simd( renderer, operation,
				    operation.lanes == 2 ? simd_writer<true, 2>( operation )
				                         : simd_writer<true, 4>( operation ) );
				simd_call( renderer, operation, name + "_sum", true,
				    ", " + hexadecimal( operation.mask ) );
			}
			output += ')';
			return;
		}
		const unsigned bits = 32u / operation.lanes;
		std::uint32_t written = 0;
		for ( unsigned lane = 0; lane < operation.lanes; ++lane )
		{
			if ( ( ( operation.mask >> lane ) & 1u ) != 0 )
			{
				written |= ( ( std::uint32_t{ 1 } << bits ) - 1u )
				    << ( bits * lane );
			}
		}
		const bool merge = operation.mask != full;
		if ( merge )
		{
			output += "((";
		}
		if ( const auto native = intrinsic( operation ); !native.empty() )
		{
			simd_call( renderer, operation, native, false, "" );
		}
		else
		{
			require_simd( renderer, operation,
			    operation.lanes == 2 ? simd_writer<false, 2>( operation )
			                         : simd_writer<false, 4>( operation ) );
			std::string tail;
			if ( operation.operation != simd_operation::compare )
			{
				tail += operation.saturate ? ", true" : ", false";
				tail += operation.destination_signed ? ", true" : ", false";
			}
			simd_call( renderer, operation, name, true, tail );
		}
		if ( merge )
		{
			output += " & " + hexadecimal( written ) + ") | (";
			renderer.expression( operation.addend );
			output += " & " + hexadecimal( ~written ) + "))";
		}
	}
}
