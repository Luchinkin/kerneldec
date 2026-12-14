#include "half.hh"
#include "nodes.hh"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

namespace kerneldec::cuda::render
{
	namespace
	{
		using enum ir::conversion_rounding;

		struct float_format
		{
			std::string_view sign;
			std::string_view infinity;
			std::string_view one;
			std::string_view canonical_nan;
		};

		float_format format_of( ir::width type )
		{
			switch ( type )
			{
			case ir::width::b16:
				return { "0x8000u", "0x7c00u", "0x3c00u", "0x7fffu" };
			case ir::width::b32:
				return {
				    "0x80000000u", "0x7f800000u", "0x3f800000u", "0x7fffffffu" };
			case ir::width::b64:
				return { "0x8000000000000000ull", "0x7ff0000000000000ull",
				    "0x3ff0000000000000ull", "0x7fffffffffffffffull" };
			default:
				break;
			}
			std::unreachable();
		}

		std::string_view rounding_suffix( ir::conversion_rounding rounding )
		{
			switch ( rounding )
			{
			case nearest_even:
				return "rn";
			case toward_zero:
				return "rz";
			case toward_negative:
				return "rd";
			case toward_positive:
				return "ru";
			}
			std::unreachable();
		}

		// Copies a helper template, replacing '$' with the name prefix and '@' with the
		// rounding suffix.
		void fill( std::string& output, std::string_view prefix, std::string_view suffix,
		    std::string_view text )
		{
			for ( const char character : text )
			{
				if ( character == '$' )
				{
					output += prefix;
				}
				else if ( character == '@' )
				{
					output += suffix;
				}
				else
				{
					output += character;
				}
			}
		}

		void write_double_view( ir::width, std::string_view prefix, std::string& output )
		{
			fill( output, prefix, {},
			    "\nstatic __device__ inline double $cvt_f64(std::uint64_t x)\n{\n"
			    "    return __longlong_as_double(x <= 0x7fffffffffffffffull ? "
			    "static_cast<long long>(x) : -static_cast<long long>(~x) - 1);\n}\n" );
		}

		void write_signed_view(
		    ir::width type, std::string_view prefix, std::string& output )
		{
			fill( output, prefix, {},
			    type == ir::width::b64
			        ? "\nstatic __device__ inline long long $cvt_s64(std::uint64_t "
			          "x)\n{\n"
			          "    return x <= 0x7fffffffffffffffull ? static_cast<long "
			          "long>(x) : "
			          "-static_cast<long long>(~x) - 1;\n}\n"
			        : "\nstatic __device__ inline int $cvt_s32(std::uint32_t x)\n{\n"
			          "    return x <= 0x7fffffffu ? static_cast<int>(x) : "
			          "-static_cast<int>(~x) - 1;\n}\n" );
		}

		void write_flush( ir::width, std::string_view prefix, std::string& output )
		{
			fill( output, prefix, {},
			    "\nstatic __device__ inline std::uint32_t $cvt_ftz(std::uint32_t "
			    "x)\n{\n"
			    "    if ((x & 0x7f800000u) == 0u)\n    {\n        return x & "
			    "0x80000000u;\n"
			    "    }\n    return (x & 0x7fffffffu) > 0x7f800000u ? 0x7fffffffu : "
			    "x;\n}\n" );
		}

		void begin_bits_helper( ir::width type, std::string_view prefix,
		    std::string_view name, std::string& output )
		{
			const auto bits = decimal( ir::bit_count( type ) );
			output += "\nstatic __device__ inline ";
			output += type_name( type );
			output += ' ';
			output += prefix;
			output += name;
			output += bits;
			output += '(';
			output += type_name( type );
			output += " x)\n{\n";
		}

		void write_canonical( ir::width type, std::string_view prefix, std::string& output )
		{
			const auto format = format_of( type );
			begin_bits_helper( type, prefix, "cvt_canonical", output );
			output += "    return (x & ~";
			output += format.sign;
			output += ") > ";
			output += format.infinity;
			output += " ? static_cast<";
			output += type_name( type );
			output += ">(";
			output += format.canonical_nan;
			output += ") : x;\n}\n";
		}

		void write_clamp_unit(
		    ir::width type, std::string_view prefix, std::string& output )
		{
			const auto format = format_of( type );
			const auto name = type_name( type );
			begin_bits_helper( type, prefix, "cvt_sat", output );
			output += "    if ((x & ";
			output += format.sign;
			output += ") != 0u || x > ";
			output += format.infinity;
			output += ")\n    {\n        return static_cast<";
			output += name;
			output += ">(0u);\n    }\n    return x > ";
			output += format.one;
			output += " ? static_cast<";
			output += name;
			output += ">(";
			output += format.one;
			output += ") : x;\n}\n";
		}

		void write_double_from_half(
		    ir::width, std::string_view prefix, std::string& output )
		{
			fill( output, prefix, {},
			    "\nstatic __device__ inline std::uint64_t $cvt_f64_f16(std::uint16_t "
			    "x)\n{\n"
			    "    if ((x & 0x7fffu) > 0x7c00u)\n    {\n"
			    "        return (static_cast<std::uint64_t>(x & 0x8000u) << 48) | "
			    "0x7ff8000000000000ull | (static_cast<std::uint64_t>(x & 0x3ffu) << "
			    "42);\n"
			    "    }\n    return static_cast<std::uint64_t>(__double_as_longlong("
			    "static_cast<double>(__half2float(__ushort_as_half(x)))));\n}\n" );
		}

		// A binary32 result is tiny when rounding the operand with an unbounded exponent
		// stays below 2^-126; scaling by 2^64 is exact and keeps that rounding normal.
		template <ir::conversion_rounding Rounding>
		void write_single_from_double_flushed(
		    ir::width, std::string_view prefix, std::string& output )
		{
			fill( output, prefix, rounding_suffix( Rounding ),
			    "\nstatic __device__ inline std::uint32_t "
			    "$cvt_f32_f64_@_ftz(std::uint64_t x)"
			    "\n{\n    const double value = $cvt_f64(x);\n"
			    "    if ((x & 0x7fffffffffffffffull) < 0x3820000000000000ull\n"
			    "        && fabsf(__double2float_@(__dmul_rn(value, "
			    "18446744073709551616.0))) "
			    "< 0x1p-62f)\n    {\n"
			    "        return static_cast<std::uint32_t>(x >> 32) & 0x80000000u;\n   "
			    " }\n"
			    "    return __float_as_uint(__double2float_@(value));\n}\n" );
		}

		// Rounding to odd in binary32 keeps enough bits for one exact binary16 rounding.
		template <ir::conversion_rounding Rounding>
		void write_half_from_double(
		    ir::width, std::string_view prefix, std::string& output )
		{
			fill( output, prefix, rounding_suffix( Rounding ),
			    "\nstatic __device__ inline std::uint16_t $cvt_f16_f64_@(std::uint64_t "
			    "x)\n{\n"
			    "    const double value = $cvt_f64(x);\n    if (value != value)\n    "
			    "{\n"
			    "        return __half_as_ushort(__double2half(value));\n    }\n"
			    "    std::uint32_t odd = __float_as_uint(__double2float_rz(value));\n"
			    "    if (static_cast<double>(__uint_as_float(odd)) != value)\n    {\n"
			    "        odd |= 1u;\n    }\n"
			    "    return "
			    "__half_as_ushort(__float2half_@(__uint_as_float(odd)));\n}\n" );
		}

		template <ir::conversion_rounding Rounding, bool Signed, bool Double>
		void write_narrow_integer(
		    ir::width type, std::string_view prefix, std::string& output )
		{
			const auto bits = ir::bit_count( type );
			const auto name = type_name( type );
			const auto suffix = rounding_suffix( Rounding );
			output += "\nstatic __device__ inline ";
			output += name;
			output += ' ';
			output += prefix;
			output += Signed ? "cvt_s" : "cvt_u";
			output += decimal( bits );
			output += Double ? "_f64_" : "_f32_";
			output += suffix;
			output += Double ? "(double x)\n{\n" : "(float x)\n{\n";
			if constexpr ( Signed )
			{
				const auto maximum
				    = decimal( ( std::uint64_t{ 1 } << ( bits - 1 ) ) - 1 );
				output += "    const int value = ";
				output += Double ? "__double2int_" : "__float2int_";
				output += suffix;
				output += "(x);\n    return static_cast<";
				output += name;
				output += ">(value < -";
				output += maximum;
				output += " - 1 ? -";
				output += maximum;
				output += " - 1 : value > ";
				output += maximum;
				output += " ? ";
				output += maximum;
				output += " : value);\n}\n";
			}
			else
			{
				const auto maximum = decimal( ( std::uint64_t{ 1 } << bits ) - 1 );
				if constexpr ( Double )
				{
					output += "    if (x != x)\n    {\n        return "
					          "static_cast<";
					output += name;
					output += ">(";
					output += decimal( std::uint64_t{ 1 } << ( bits - 1 ) );
					output += "u);\n    }\n";
				}
				output += "    const unsigned value = ";
				output += Double ? "__double2uint_" : "__float2uint_";
				output += suffix;
				output += "(x);\n    return static_cast<";
				output += name;
				output += ">(value > ";
				output += maximum;
				output += "u ? ";
				output += maximum;
				output += "u : value);\n}\n";
			}
		}

		constexpr helper_writer single_from_double_flushed[]{
		    write_single_from_double_flushed<nearest_even>,
		    write_single_from_double_flushed<toward_zero>,
		    write_single_from_double_flushed<toward_negative>,
		    write_single_from_double_flushed<toward_positive>,
		};

		constexpr helper_writer half_from_double[]{
		    nullptr,
		    write_half_from_double<toward_zero>,
		    write_half_from_double<toward_negative>,
		    write_half_from_double<toward_positive>,
		};

		template <ir::conversion_rounding Rounding>
		constexpr helper_writer narrow_integers[ 2 ][ 2 ]{
		    { write_narrow_integer<Rounding, false, false>,
		        write_narrow_integer<Rounding, false, true> },
		    { write_narrow_integer<Rounding, true, false>,
		        write_narrow_integer<Rounding, true, true> },
		};

		helper_writer narrow_integer_writer(
		    ir::conversion_rounding rounding, bool signed_result, bool double_source )
		{
			switch ( rounding )
			{
			case nearest_even:
				return narrow_integers<nearest_even>[ signed_result ]
				                                    [ double_source ];
			case toward_zero:
				return narrow_integers<toward_zero>[ signed_result ]
				                                   [ double_source ];
			case toward_negative:
				return narrow_integers<toward_negative>[ signed_result ]
				                                       [ double_source ];
			case toward_positive:
				return narrow_integers<toward_positive>[ signed_result ]
				                                       [ double_source ];
			}
			std::unreachable();
		}

		void require_half( context& renderer )
		{
			require_half_header( renderer, ir::half_format::binary16 );
		}

		// Rounding to odd in binary32 keeps enough bits for one exact bfloat16 rounding. A NaN
		// keeps its binary32 payload, as cvt.bf16.f64 does on every target.
		template <ir::conversion_rounding Rounding>
		void write_brain_from_double(
		    ir::width, std::string_view prefix, std::string& output )
		{
			fill( output, prefix, rounding_suffix( Rounding ),
			    "\nstatic __device__ inline std::uint16_t "
			    "$cvt_bf16_f64_@(std::uint64_t "
			    "x)\n{\n"
			    "    const double value = $cvt_f64(x);\n    if (value != value)\n    "
			    "{\n"
			    "        return static_cast<std::uint16_t>("
			    "__float_as_uint(__double2float_rn(value)) >> 16);\n    }\n"
			    "    std::uint32_t odd = __float_as_uint(__double2float_rz(value));\n"
			    "    if (static_cast<double>(__uint_as_float(odd)) != value)\n    {\n"
			    "        odd |= 1u;\n    }\n"
			    "    return "
			    "__bfloat16_as_ushort(__float2bfloat16_@(__uint_as_float(odd)));\n}"
			    "\n" );
		}

		constexpr helper_writer brain_from_double[]{
		    write_brain_from_double<nearest_even>,
		    write_brain_from_double<toward_zero>,
		    write_brain_from_double<toward_negative>,
		    write_brain_from_double<toward_positive>,
		};

		template <ir::half_format Format>
		void write_relu( ir::width, std::string_view prefix, std::string& output )
		{
			const bool brain = Format == ir::half_format::bfloat16;
			fill( output, prefix, {},
			    brain ? "\nstatic __device__ inline std::uint16_t "
			            "$cvt_relu_bf16(std::uint16_t "
			            "x)\n{\n    if ((x & 0x7fffu) > 0x7f80u)\n"
			          : "\nstatic __device__ inline std::uint16_t "
			            "$cvt_relu_f16(std::uint16_t "
			            "x)\n{\n    if ((x & 0x7fffu) > 0x7c00u)\n" );
			output
			    += "    {\n        return static_cast<std::uint16_t>(0x7fffu);\n    }\n"
			       "    return (x & 0x8000u) != 0u ? static_cast<std::uint16_t>(0u) : "
			       "x;\n}\n";
		}

		template <ir::half_format Format>
		void write_saturate_finite(
		    ir::width, std::string_view prefix, std::string& output )
		{
			fill( output, prefix, {},
			    Format == ir::half_format::bfloat16
			        ? "\nstatic __device__ inline std::uint16_t $cvt_satfinite_bf16("
			          "std::uint16_t x)\n{\n    return (x & 0x7fffu) == 0x7f80u ? "
			          "static_cast<std::uint16_t>((x & 0x8000u) | 0x7f7fu) : x;\n}\n"
			        : "\nstatic __device__ inline std::uint16_t $cvt_satfinite_f16("
			          "std::uint16_t x)\n{\n    return (x & 0x7fffu) == 0x7c00u ? "
			          "static_cast<std::uint16_t>((x & 0x8000u) | 0x7bffu) : x;\n}\n" );
		}

		void brain_value( context& renderer, ir::expression_id value )
		{
			require_half_header( renderer, ir::half_format::bfloat16 );
			renderer.output() += "__ushort_as_bfloat16(";
			renderer.argument( value );
			renderer.output() += ')';
		}

		void require_double_view( context& renderer )
		{
			renderer.require_helper( write_double_view, ir::width::b64 );
		}

		void call( context& renderer, std::string_view name, ir::expression_id value,
		    std::string_view suffix = {} )
		{
			auto& output = renderer.output();
			output += renderer.prefix();
			output += name;
			output += suffix;
			output += '(';
			renderer.argument( value );
			output += ')';
		}

		void float_view( context& renderer, ir::expression_id value )
		{
			if ( renderer.try_float( value ) )
			{
				return;
			}
			auto& output = renderer.output();
			switch ( renderer.at( value ).type )
			{
			case ir::width::b16:
				require_half( renderer );
				output += "__ushort_as_half(";
				renderer.argument( value );
				output += ')';
				return;
			case ir::width::b32:
				output += "__uint_as_float(";
				renderer.argument( value );
				output += ')';
				return;
			case ir::width::b64:
				require_double_view( renderer );
				call( renderer, "cvt_f64", value );
				return;
			default:
				break;
			}
			std::unreachable();
		}

		std::string_view begin_bits( context& renderer, ir::width type )
		{
			auto& output = renderer.output();
			switch ( type )
			{
			case ir::width::b16:
				require_half( renderer );
				output += "__half_as_ushort(";
				return ")";
			case ir::width::b32:
				output += "__float_as_uint(";
				return ")";
			case ir::width::b64:
				output += "static_cast<std::uint64_t>(__double_as_longlong(";
				return "))";
			default:
				break;
			}
			std::unreachable();
		}

		void float_call( context& renderer, std::string_view name, ir::expression_id value )
		{
			renderer.output() += name;
			renderer.output() += '(';
			float_view( renderer, value );
			renderer.output() += ')';
		}

		void float_function( context& renderer, std::string_view name,
		    ir::expression_id value, ir::width type )
		{
			const auto close = begin_bits( renderer, type );
			float_call( renderer, name, value );
			renderer.output() += close;
		}

		// The directed tiny-result and half-to-double helpers return bits, not values.
		bool native_conversion(
		    const ir::float_convert& operation, ir::width source, ir::width type )
		{
			return ( type == ir::width::b32 && !operation.flush_tiny )
			    || ( type == ir::width::b64 && source != ir::width::b16 );
		}

		void convert_float( context& renderer, const ir::float_convert& operation,
		    ir::width source, ir::width type )
		{
			if ( type == ir::width::b64 )
			{
				float_call( renderer, "static_cast<double>", operation.value );
			}
			else if ( source == ir::width::b16 )
			{
				float_call( renderer, "__half2float", operation.value );
			}
			else
			{
				renderer.output() += "__double2float_";
				float_call( renderer, rounding_suffix( operation.rounding ),
				    operation.value );
			}
		}

		std::string_view integral_name( ir::width type, ir::conversion_rounding rounding )
		{
			constexpr std::string_view names[ 3 ][ 4 ]{
			    { "hrint", "htrunc", "hfloor", "hceil" },
			    { "rintf", "truncf", "floorf", "ceilf" },
			    { "rint", "trunc", "floor", "ceil" },
			};
			const auto format = type == ir::width::b16 ? 0
			    : type == ir::width::b32               ? 1
			                                           : 2;
			return names[ format ][ std::to_underlying( rounding ) ];
		}

		void convert_integer(
		    context& renderer, const ir::integer_to_float& operation, ir::width type )
		{
			const auto source = renderer.at( operation.value ).type;
			const bool wide = source == ir::width::b64;
			auto& output = renderer.output();
			output += wide ? ( operation.signed_source ? "__ll" : "__ull" )
			               : ( operation.signed_source ? "__int" : "__uint" );
			const bool brain = operation.result_format == ir::half_format::bfloat16;
			output += brain              ? "2bfloat16_"
			    : type == ir::width::b16 ? "2half_"
			    : type == ir::width::b32 ? "2float_"
			                             : "2double_";
			// Every 32-bit integer is exact in binary64, which only offers _rn.
			output += !wide && type == ir::width::b64
			    ? "rn"
			    : rounding_suffix( operation.rounding );
			output += '(';
			if ( operation.signed_source )
			{
				renderer.require_helper( write_signed_view, source );
				call( renderer, wide ? "cvt_s64" : "cvt_s32", operation.value );
			}
			else
			{
				renderer.argument( operation.value );
			}
			output += ')';
		}

		void single_value( context& renderer, ir::expression_id value )
		{
			if ( renderer.at( value ).type == ir::width::b16 )
			{
				renderer.output() += "__half2float(";
				float_view( renderer, value );
				renderer.output() += ')';
				return;
			}
			float_view( renderer, value );
		}

		template <ir::half_format Format>
		void write_lane_pair(
		    std::string_view name, std::string_view prefix, std::string& output )
		{
			const auto suffix = Format == ir::half_format::bfloat16 ? "bf16" : "f16";
			const auto lane = std::string( prefix ) + std::string( name ) + suffix;
			output += "\nstatic __device__ inline std::uint32_t ";
			output += lane;
			output += "x2(std::uint32_t x)\n{\n    return static_cast<std::uint32_t>(";
			output += lane;
			output += "(static_cast<std::uint16_t>(x))) | (static_cast<std::uint32_t>(";
			output += lane;
			output += "(static_cast<std::uint16_t>(x >> 16))) << 16);\n}\n";
		}

		template <ir::half_format Format>
		void write_relu_pair( ir::width, std::string_view prefix, std::string& output )
		{
			write_lane_pair<Format>( "cvt_relu_", prefix, output );
		}

		template <ir::half_format Format>
		void write_saturate_finite_pair(
		    ir::width, std::string_view prefix, std::string& output )
		{
			write_lane_pair<Format>( "cvt_satfinite_", prefix, output );
		}

		void write_mma_header( ir::width, std::string_view, std::string& output )
		{
			output += "\n#include <mma.h>\n";
		}

		void write_fp8_header( ir::width, std::string_view, std::string& output )
		{
			output += "\n#include <cuda_fp8.h>\n";
		}

		void write_fp6_header( ir::width, std::string_view, std::string& output )
		{
			output += "\n#include <cuda_fp6.h>\n";
		}

		void write_fp4_header( ir::width, std::string_view, std::string& output )
		{
			output += "\n#include <cuda_fp4.h>\n";
		}

		// Views a b32 pair as the raw packed struct the cuda_fp8/fp6/fp4 intrinsics take, low
		// half in x.
		template <ir::half_format Format>
		void write_pair_raw( ir::width, std::string_view prefix, std::string& output )
		{
			const bool brain = Format == ir::half_format::bfloat16;
			const std::string_view type = brain ? "__nv_bfloat162_raw" : "__half2_raw";
			output += "\nstatic __device__ inline ";
			output += type;
			output += ' ';
			output += prefix;
			output += brain ? "bfloat162_raw" : "half2_raw";
			output += "(std::uint32_t x)\n{\n    ";
			output += type;
			output += " raw;\n    raw.x = static_cast<unsigned short>(x);\n"
			          "    raw.y = static_cast<unsigned short>(x >> 16);\n    return "
			          "raw;\n}\n";
		}

		template <ir::half_format Format>
		void write_pair_bits( ir::width, std::string_view prefix, std::string& output )
		{
			const bool brain = Format == ir::half_format::bfloat16;
			output += "\nstatic __device__ inline std::uint32_t ";
			output += prefix;
			output += brain ? "bfloat162_bits(__nv_bfloat162_raw"
			                : "half2_bits(__half2_raw";
			output += " raw)\n{\n    return static_cast<std::uint32_t>(raw.x) | "
			          "(static_cast<std::uint32_t>(raw.y) << 16);\n}\n";
		}

		struct narrow_spelling
		{
			std::string_view name;
			std::string_view family;
			std::string_view interpretation;
			std::string_view signs;
			std::string_view sign_shift;
			std::string_view lane;
			helper_writer header;
		};

		const narrow_spelling& spelling_of( ir::narrow_format format )
		{
			static constexpr narrow_spelling spellings[]{
			    { "e4m3x2", "fp8x2", "__NV_E4M3", "0x8080u", "7", "0xffu",
			        write_fp8_header },
			    { "e5m2x2", "fp8x2", "__NV_E5M2", "0x8080u", "7", "0xffu",
			        write_fp8_header },
			    { "e2m3x2", "fp6x2", "__NV_E2M3", "0x2020u", "5", "0xffu",
			        write_fp6_header },
			    { "e3m2x2", "fp6x2", "__NV_E3M2", "0x2020u", "5", "0xffu",
			        write_fp6_header },
			    { "e2m1x2", "fp4x2", "__NV_E2M1", "0x88u", "3", "0xfu",
			        write_fp4_header },
			    { "ue8m0x2", "e8m0x2", {}, {}, {}, {}, write_fp8_header },
			    { "ue5m3x2", "ue5m3x2", {}, {}, {}, {}, write_fp8_header },
			};
			return spellings[ std::to_underlying( format ) ];
		}

		// Pack results carry NaN as the positive 0x7f, so .relu only clears negative lanes.
		template <ir::narrow_format Format>
		void write_narrow_relu(
		    ir::width type, std::string_view prefix, std::string& output )
		{
			const auto& spelling = spelling_of( Format );
			const auto name = type_name( type );
			output += "\nstatic __device__ inline ";
			output += name;
			output += ' ';
			output += prefix;
			output += "cvt_relu_";
			output += spelling.name;
			output += '(';
			output += name;
			output += " x)\n{\n    return static_cast<";
			output += name;
			output += ">(x & ~(((x & ";
			output += spelling.signs;
			output += ") >> ";
			output += spelling.sign_shift;
			output += ") * ";
			output += spelling.lane;
			output += "));\n}\n";
		}

		helper_writer narrow_relu_writer( ir::narrow_format format )
		{
			switch ( format )
			{
			case ir::narrow_format::e4m3:
				return write_narrow_relu<ir::narrow_format::e4m3>;
			case ir::narrow_format::e5m2:
				return write_narrow_relu<ir::narrow_format::e5m2>;
			case ir::narrow_format::e2m3:
				return write_narrow_relu<ir::narrow_format::e2m3>;
			case ir::narrow_format::e3m2:
				return write_narrow_relu<ir::narrow_format::e3m2>;
			case ir::narrow_format::e2m1:
				return write_narrow_relu<ir::narrow_format::e2m1>;
			case ir::narrow_format::ue8m0:
			case ir::narrow_format::ue5m3:
				break;
			}
			std::unreachable();
		}

		// sm_120: NaN becomes 0x7fffe000, except that .rna truncates it like a finite
		// operand's bits (rounding up overflows into the exponent) and .rna.satfinite then
		// lowers every all-ones exponent by one unit in the last place.
		template <ir::tf32_rounding Rounding, bool Finite, bool Relu>
		void write_tf32( ir::width, std::string_view prefix, std::string& output )
		{
			constexpr std::string_view names[]{ "rn", "rna", "rz" };
			output += "\nstatic __device__ inline std::uint32_t ";
			output += prefix;
			output += "cvt_tf32_";
			output += names[ std::to_underlying( Rounding ) ];
			output += Finite ? "_satfinite" : "";
			output += Relu ? "_relu" : "";
			output += "(std::uint32_t x)\n{\n    const std::uint32_t magnitude = x & "
			          "0x7fffffffu;\n";
			if constexpr ( Rounding == ir::tf32_rounding::nearest_away )
			{
				output
				    += "    const std::uint32_t result = magnitude > 0x7f800000u ? "
				       "x & "
				       "0xffffe000u : ((magnitude + 0x1000u) & 0xffffe000u) | (x & "
				       "0x80000000u);\n    return (result & 0x7f800000u) == "
				       "0x7f800000u ? "
				       "result - 0x2000u : result;\n}\n";
				return;
			}
			output += "    if (magnitude > 0x7f800000u)\n    {\n        return "
			          "0x7fffe000u;\n"
			          "    }\n";
			if constexpr ( Relu )
			{
				output += "    if ((x & 0x80000000u) != 0u)\n    {\n        return "
				          "0u;\n    }\n";
			}
			output += "    std::uint32_t result = (magnitude";
			if constexpr ( Rounding == ir::tf32_rounding::nearest_even )
			{
				output += " + 0xfffu + ((magnitude >> 13) & 1u)";
			}
			output += ") & 0xffffe000u;\n";
			if constexpr ( Finite )
			{
				output += "    if (result >= 0x7f800000u)\n    {\n        result = "
				          "0x7f7fe000u;\n    }\n";
			}
			output += "    return result | (x & 0x80000000u);\n}\n";
		}

		template <ir::tf32_rounding Rounding>
		constexpr helper_writer tf32_writers[ 2 ][ 2 ]{
		    { write_tf32<Rounding, false, false>, write_tf32<Rounding, false, true> },
		    { write_tf32<Rounding, true, false>, write_tf32<Rounding, true, true> },
		};

		std::string_view round_mode( ir::conversion_rounding rounding )
		{
			switch ( rounding )
			{
			case nearest_even:
				return "cudaRoundNearest";
			case toward_zero:
				return "cudaRoundZero";
			case toward_negative:
				return "cudaRoundMinInf";
			case toward_positive:
				return "cudaRoundPosInf";
			}
			std::unreachable();
		}

		bool is_unsigned( ir::narrow_format format )
		{
			return format == ir::narrow_format::ue8m0
			    || format == ir::narrow_format::ue5m3;
		}

		std::string_view instruction_format_name( ir::instruction_format format )
		{
			constexpr std::string_view names[]{ "f16", "bf16", "f32", "f16x2", "bf16x2",
			    "tf32", "e4m3x2", "e5m2x2", "e2m3x2", "e3m2x2", "e2m1x2", "ue5m3x2",
			    "s2f6x2", "e4m3x4", "e5m2x4", "e2m3x4", "e3m2x4", "e2m1x4" };
			return names[ std::to_underlying( format ) ];
		}

		bool is_quad( ir::instruction_format format )
		{
			return format == ir::instruction_format::e4m3x4
			    || format == ir::instruction_format::e5m2x4
			    || format == ir::instruction_format::e2m3x4
			    || format == ir::instruction_format::e3m2x4
			    || format == ir::instruction_format::e2m1x4;
		}

		std::string instruction_name( const ir::convert_instruction& operation )
		{
			constexpr std::string_view roundings[]{ "rn", "rz", "rp", "rs", "rm" };
			std::string result = "cvt.";
			result += roundings[ std::to_underlying( operation.rounding ) ];
			result += operation.flush_subnormal ? ".ftz" : "";
			result += operation.saturate ? ".sat" : "";
			result += operation.saturate_finite ? ".satfinite" : "";
			result += operation.relu ? ".relu" : "";
			result += operation.positive_zero ? ".pzo" : "";
			switch ( operation.scale )
			{
			case ir::conversion_scale::none:
				break;
			case ir::conversion_scale::single:
				result += ".scaled::n1::ue8m0";
				break;
			case ir::conversion_scale::pair:
				result += ".scaled::n2::ue8m0";
				break;
			}
			result += '.';
			result += instruction_format_name( operation.destination_format );
			result += '.';
			result += instruction_format_name( operation.source_format );
			return result;
		}

		std::string_view constraint( ir::width type )
		{
			return type == ir::width::b64 ? "l" : type == ir::width::b32 ? "r" : "h";
		}
	}

	void emit( context& renderer, const ir::narrow_pack& operation, ir::width type )
	{
		auto& output = renderer.output();
		const auto& spelling = spelling_of( operation.format );
		renderer.require_helper( spelling.header, ir::width::b16 );
		if ( operation.relu )
		{
			renderer.require_helper( narrow_relu_writer( operation.format ), type );
			output += renderer.prefix();
			output += "cvt_relu_";
			output += spelling.name;
			output += '(';
		}
		output += "__nv_cvt_";
		switch ( operation.source )
		{
		case ir::narrow_source::binary32:
			output += "float2_to_";
			output += spelling.family;
			output += "(make_float2(__uint_as_float(";
			renderer.argument( operation.low );
			output += "), __uint_as_float(";
			renderer.argument( operation.high );
			output += "))";
			break;
		case ir::narrow_source::binary16x2:
			renderer.require_helper(
			    write_pair_raw<ir::half_format::binary16>, ir::width::b32 );
			output += operation.format == ir::narrow_format::ue5m3 ? "half2raw_to_"
			                                                       : "halfraw2_to_";
			output += spelling.family;
			output += '(';
			call( renderer, "half2_raw", operation.high );
			break;
		case ir::narrow_source::bfloat16x2:
			renderer.require_helper(
			    write_pair_raw<ir::half_format::bfloat16>, ir::width::b32 );
			output += is_unsigned( operation.format ) ? "bfloat162raw_to_"
			                                          : "bfloat16raw2_to_";
			output += spelling.family;
			output += '(';
			call( renderer, "bfloat162_raw", operation.high );
			break;
		}
		switch ( operation.format )
		{
		case ir::narrow_format::e4m3:
		case ir::narrow_format::e5m2:
			output += ", __NV_SATFINITE, ";
			output += spelling.interpretation;
			break;
		case ir::narrow_format::e2m3:
		case ir::narrow_format::e3m2:
		case ir::narrow_format::e2m1:
			output += ", ";
			output += spelling.interpretation;
			output += ", ";
			output += round_mode( operation.rounding );
			break;
		case ir::narrow_format::ue8m0:
		case ir::narrow_format::ue5m3:
			output
			    += operation.saturate_finite ? ", __NV_SATFINITE, " : ", __NV_NOSAT, ";
			output += round_mode( operation.rounding );
			break;
		}
		output += operation.relu ? "))" : ")";
	}

	void emit( context& renderer, const ir::narrow_unpack& operation, ir::width )
	{
		auto& output = renderer.output();
		const auto& spelling = spelling_of( operation.format );
		const bool brain = operation.result_format == ir::half_format::bfloat16;
		renderer.require_helper( spelling.header, ir::width::b16 );
		renderer.require_helper( brain ? write_pair_bits<ir::half_format::bfloat16>
		                               : write_pair_bits<ir::half_format::binary16>,
		    ir::width::b32 );
		output += renderer.prefix();
		output += brain ? "bfloat162_bits(__nv_cvt_" : "half2_bits(__nv_cvt_";
		output += spelling.family;
		output += brain ? "_to_bf162raw(" : "_to_halfraw2(";
		renderer.argument( operation.value );
		if ( !is_unsigned( operation.format ) )
		{
			output += ", ";
			output += spelling.interpretation;
		}
		output += "))";
	}

	void emit( context& renderer, const ir::tf32_convert& operation, ir::width )
	{
		auto& output = renderer.output();
		if ( operation.rounding == ir::tf32_rounding::nearest_away
		    && !operation.saturate_finite )
		{
			renderer.require_helper( write_mma_header, ir::width::b32 );
			output += "__float_as_uint(nvcuda::wmma::__float_to_tf32(";
			float_view( renderer, operation.value );
			output += "))";
			return;
		}
		const auto finite = operation.saturate_finite ? 1 : 0;
		const auto relu = operation.relu ? 1 : 0;
		helper_writer writer{};
		std::string_view name;
		switch ( operation.rounding )
		{
		case ir::tf32_rounding::nearest_even:
			writer = tf32_writers<ir::tf32_rounding::nearest_even>[ finite ][ relu ];
			name = "cvt_tf32_rn";
			break;
		case ir::tf32_rounding::nearest_away:
			writer = tf32_writers<ir::tf32_rounding::nearest_away>[ finite ][ relu ];
			name = "cvt_tf32_rna";
			break;
		case ir::tf32_rounding::toward_zero:
			writer = tf32_writers<ir::tf32_rounding::toward_zero>[ finite ][ relu ];
			name = "cvt_tf32_rz";
			break;
		}
		renderer.require_helper( writer, ir::width::b32 );
		std::string suffix( finite != 0 ? "_satfinite" : "" );
		suffix += relu != 0 ? "_relu" : "";
		call( renderer, name, operation.value, suffix );
	}

	bool context::try_float_conversion( ir::expression_id id )
	{
		const auto& value = at( id );
		if ( value.type != ir::width::b32 && value.type != ir::width::b64 )
		{
			return false;
		}
		if ( const auto* operation = std::get_if<ir::integer_to_float>( &value.operation ) )
		{
			convert_integer( *this, *operation, value.type );
			return true;
		}
		if ( const auto* operation = std::get_if<ir::float_convert>( &value.operation ) )
		{
			const auto source = at( operation->value ).type;
			if ( !native_conversion( *operation, source, value.type ) )
			{
				return false;
			}
			convert_float( *this, *operation, source, value.type );
			return true;
		}
		if ( const auto* operation
		    = std::get_if<ir::float_round_integral>( &value.operation ) )
		{
			float_call( *this, integral_name( value.type, operation->rounding ),
			    operation->value );
			return true;
		}
		return false;
	}

	void emit( context& renderer, const ir::float_convert& operation, ir::width type )
	{
		auto& output = renderer.output();
		const auto source = renderer.at( operation.value ).type;
		if ( native_conversion( operation, source, type ) )
		{
			const auto close = begin_bits( renderer, type );
			convert_float( renderer, operation, source, type );
			output += close;
			return;
		}
		if ( type == ir::width::b64 )
		{
			require_half( renderer );
			renderer.require_helper( write_double_from_half, ir::width::b64 );
			call( renderer, "cvt_f64_f16", operation.value );
			return;
		}
		const auto suffix = std::string( rounding_suffix( operation.rounding ) );
		if ( type == ir::width::b32 )
		{
			require_double_view( renderer );
			renderer.require_helper(
			    single_from_double_flushed[ std::to_underlying( operation.rounding ) ],
			    ir::width::b32 );
			call( renderer, "cvt_f32_f64_" + suffix + "_ftz", operation.value );
			return;
		}
		if ( operation.result_format == ir::half_format::bfloat16 )
		{
			require_half_header( renderer, ir::half_format::bfloat16 );
			if ( source == ir::width::b32 )
			{
				output += "__bfloat16_as_ushort(__float2bfloat16_" + suffix + '(';
				float_view( renderer, operation.value );
				output += "))";
				return;
			}
			require_double_view( renderer );
			renderer.require_helper(
			    brain_from_double[ std::to_underlying( operation.rounding ) ],
			    ir::width::b16 );
			call( renderer, "cvt_bf16_f64_" + suffix, operation.value );
			return;
		}
		if ( source == ir::width::b32 )
		{
			float_function( renderer, "__float2half_" + suffix, operation.value, type );
			return;
		}
		if ( operation.rounding == nearest_even )
		{
			float_function( renderer, "__double2half", operation.value, type );
			return;
		}
		require_half( renderer );
		require_double_view( renderer );
		renderer.require_helper(
		    half_from_double[ std::to_underlying( operation.rounding ) ], ir::width::b16 );
		call( renderer, "cvt_f16_f64_" + suffix, operation.value );
	}

	void emit( context& renderer, const ir::float_round_integral& operation, ir::width type )
	{
		const auto name = integral_name( type, operation.rounding );
		if ( operation.format == ir::half_format::bfloat16 )
		{
			auto& output = renderer.output();
			output += "__bfloat16_as_ushort(";
			output += name;
			output += '(';
			brain_value( renderer, operation.value );
			output += "))";
			return;
		}
		float_function( renderer, name, operation.value, type );
	}

	void emit( context& renderer, const ir::integer_to_float& operation, ir::width type )
	{
		std::string_view close = ")";
		if ( operation.result_format == ir::half_format::bfloat16 )
		{
			require_half_header( renderer, ir::half_format::bfloat16 );
			renderer.output() += "__bfloat16_as_ushort(";
		}
		else
		{
			close = begin_bits( renderer, type );
		}
		convert_integer( renderer, operation, type );
		renderer.output() += close;
	}

	void emit( context& renderer, const ir::float_to_integer& operation, ir::width type )
	{
		auto& output = renderer.output();
		const bool double_source = renderer.at( operation.value ).type == ir::width::b64;
		const auto suffix = rounding_suffix( operation.rounding );
		if ( type == ir::width::b8 || type == ir::width::b16 )
		{
			renderer.require_helper( narrow_integer_writer( operation.rounding,
			                             operation.signed_result, double_source ),
			    type );
			output += renderer.prefix();
			output += operation.signed_result ? "cvt_s" : "cvt_u";
			output += decimal( ir::bit_count( type ) );
			output += double_source ? "_f64_" : "_f32_";
			output += suffix;
			output += '(';
			single_value( renderer, operation.value );
			output += ')';
			return;
		}
		const bool wide = type == ir::width::b64;
		renderer.begin_cast( type );
		output += double_source ? "__double2" : "__float2";
		output += wide ? ( operation.signed_result ? "ll_" : "ull_" )
		               : ( operation.signed_result ? "int_" : "uint_" );
		output += suffix;
		output += '(';
		single_value( renderer, operation.value );
		output += "))";
	}

	void emit( context& renderer, const ir::float_flush_subnormal& operation, ir::width )
	{
		renderer.require_helper( write_flush, ir::width::b32 );
		call( renderer, "cvt_ftz", operation.value );
	}

	void emit( context& renderer, const ir::float_canonicalize_nan& operation, ir::width type )
	{
		renderer.require_helper( write_canonical, type );
		call(
		    renderer, "cvt_canonical", operation.value, decimal( ir::bit_count( type ) ) );
	}

	void emit( context& renderer, const ir::float_clamp_unit& operation, ir::width type )
	{
		renderer.require_helper( write_clamp_unit, type );
		call( renderer, "cvt_sat", operation.value, decimal( ir::bit_count( type ) ) );
	}

	void emit( context& renderer, const ir::float_relu& operation, ir::width type )
	{
		const bool brain = operation.format == ir::half_format::bfloat16;
		renderer.require_helper( brain ? write_relu<ir::half_format::bfloat16>
		                               : write_relu<ir::half_format::binary16>,
		    ir::width::b16 );
		const std::string_view name = brain ? "cvt_relu_bf16" : "cvt_relu_f16";
		if ( type == ir::width::b32 )
		{
			renderer.require_helper( brain ? write_relu_pair<ir::half_format::bfloat16>
			                               : write_relu_pair<ir::half_format::binary16>,
			    ir::width::b32 );
			call( renderer, name, operation.value, "x2" );
			return;
		}
		call( renderer, name, operation.value );
	}

	void emit( context& renderer, const ir::float_saturate_finite& operation, ir::width type )
	{
		const bool brain = operation.format == ir::half_format::bfloat16;
		renderer.require_helper( brain ? write_saturate_finite<ir::half_format::bfloat16>
		                               : write_saturate_finite<ir::half_format::binary16>,
		    ir::width::b16 );
		const std::string_view name = brain ? "cvt_satfinite_bf16" : "cvt_satfinite_f16";
		if ( type == ir::width::b32 )
		{
			renderer.require_helper( brain
			        ? write_saturate_finite_pair<ir::half_format::bfloat16>
			        : write_saturate_finite_pair<ir::half_format::binary16>,
			    ir::width::b32 );
			call( renderer, name, operation.value, "x2" );
			return;
		}
		call( renderer, name, operation.value );
	}

	// Inline asm has no 8-bit constraint. Bind .b8 operands as .b16 and
	// move them through .b8 registers inside the block.
	void emit( context& renderer, const ir::convert_instruction& operation )
	{
		auto& output = renderer.output();
		const auto result_type = renderer.kernel().variables[ operation.destination.index ];
		const bool byte_result = result_type == ir::width::b8;
		std::string registers;
		std::string moves;
		std::string sources;
		const bool quad = is_quad( operation.destination_format );
		for ( std::size_t index = 0; index < operation.sources.size(); ++index )
		{
			sources += index == 0    ? ( quad ? ", {" : ", " )
			    : quad && index == 4 ? "}, "
			                         : ", ";
			const auto operand = "%" + decimal( index + 1 );
			if ( renderer.at( operation.sources[ index ] ).type != ir::width::b8 )
			{
				sources += operand;
				continue;
			}
			const auto byte = "kd_b" + decimal( index );
			registers += registers.empty() ? ".reg .b8 " : ", ";
			registers += byte + ", " + byte + "_high";
			moves += "mov.b16 {" + byte + ", " + byte + "_high}, " + operand + "; ";
			sources += byte;
		}
		if ( byte_result )
		{
			registers += registers.empty() ? ".reg .b8 kd_d" : ", kd_d";
		}
		std::string instruction = instruction_name( operation );
		instruction += byte_result ? " kd_d" : " %0";
		instruction += sources;
		instruction += ';';
		if ( !registers.empty() )
		{
			instruction = "{ " + registers + "; " + moves + instruction
			    + ( byte_result ? " mov.b16 %0, {kd_d, 0};" : "" ) + " }";
		}
		std::string result_name;
		if ( byte_result )
		{
			result_name = std::string( renderer.prefix() ) + "cvt_byte";
			output += "{ std::uint16_t ";
			output += result_name;
			output += "; ";
		}
		output += "asm(\"";
		output += instruction;
		output += "\" : \"=";
		output += constraint( result_type );
		output += "\"(";
		if ( byte_result )
		{
			output += result_name;
		}
		else
		{
			renderer.name( 'r', operation.destination.index );
		}
		output += ") : ";
		for ( std::size_t index = 0; index < operation.sources.size(); ++index )
		{
			const auto source = operation.sources[ index ];
			const auto type = renderer.at( source ).type;
			const auto bound = type == ir::width::b8 ? ir::width::b16 : type;
			output += index == 0 ? "\"" : ", \"";
			output += constraint( bound );
			output += "\"(";
			renderer.cast( source, bound );
			output += ')';
		}
		output += ')';
		if ( byte_result )
		{
			output += "; ";
			renderer.name( 'r', operation.destination.index );
			output += " = static_cast<std::uint8_t>(";
			output += result_name;
			output += "); }";
		}
	}
}
