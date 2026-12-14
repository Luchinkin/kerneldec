#include "half.hh"

#include "nodes.hh"

#include <array>
#include <initializer_list>
#include <string>
#include <string_view>
#include <utility>

namespace kerneldec::cuda::render
{
	namespace
	{
		using ir::half_format;

		struct format_names
		{
			std::string_view type;
			std::string_view pair_type;
			std::string_view from_bits;
			std::string_view to_bits;
			std::string_view pair;
			std::string_view low;
			std::string_view high;
			std::string_view suffix;
			std::string_view infinity;
		};

		constexpr format_names binary16_names{ "__half", "__half2", "__ushort_as_half",
		    "__half_as_ushort", "__halves2half2", "__low2half", "__high2half", "f16",
		    "0x7c00u" };
		constexpr format_names bfloat16_names{ "__nv_bfloat16", "__nv_bfloat162",
		    "__ushort_as_bfloat16", "__bfloat16_as_ushort", "__halves2bfloat162",
		    "__low2bfloat16", "__high2bfloat16", "bf16", "0x7f80u" };

		const format_names& names_of( half_format format )
		{
			return format == half_format::bfloat16 ? bfloat16_names : binary16_names;
		}

		// Copies a helper template, replacing '$' with the name prefix and '#' with the
		// format suffix.
		void fill( std::string& output, std::string_view prefix, std::string_view suffix,
		    std::string_view text )
		{
			for ( const char character : text )
			{
				if ( character == '$' )
				{
					output += prefix;
				}
				else if ( character == '#' )
				{
					output += suffix;
				}
				else
				{
					output += character;
				}
			}
		}

		void write_binary16_header( ir::width, std::string_view, std::string& output )
		{
			output += "\n#include <cuda_fp16.h>\n";
		}

		void write_bfloat16_header( ir::width, std::string_view, std::string& output )
		{
			output += "\n#include <cuda_bf16.h>\n";
		}

		template <half_format Format>
		void write_pair_views( ir::width, std::string_view prefix, std::string& output )
		{
			const auto& names = names_of( Format );
			std::string text = "\nstatic __device__ inline ";
			text += names.pair_type;
			text += " $#x2(std::uint32_t x)\n{\n    return ";
			text += names.pair;
			text += '(';
			text += names.from_bits;
			text += "(static_cast<unsigned short>(x)), ";
			text += names.from_bits;
			text += "(static_cast<unsigned short>(x >> 16)));\n}\n";
			text += "\nstatic __device__ inline std::uint32_t $#x2_bits(";
			text += names.pair_type;
			text += " x)\n{\n    return ";
			text += names.to_bits;
			text += '(';
			text += names.low;
			text += "(x)) | static_cast<std::uint32_t>(";
			text += names.to_bits;
			text += '(';
			text += names.high;
			text += "(x))) << 16;\n}\n";
			fill( output, prefix, names.suffix, text );
		}

		void write_lanes( std::string& output, std::string_view prefix,
		    std::string_view name, unsigned arity )
		{
			constexpr std::array<std::string_view, 3> parameters{ "a", "b", "c" };
			output += "\nstatic __device__ inline std::uint32_t ";
			output += prefix;
			output += name;
			output += "x2(";
			for ( unsigned index = 0; index < arity; ++index )
			{
				output += index == 0 ? "" : ", ";
				output += "std::uint32_t ";
				output += parameters[ index ];
			}
			output += ")\n{\n";
			for ( const bool high : { false, true } )
			{
				output += high ? "    const std::uint32_t high = "
				               : "    const std::uint32_t low = ";
				output += prefix;
				output += name;
				output += '(';
				for ( unsigned index = 0; index < arity; ++index )
				{
					output += index == 0 ? "" : ", ";
					output += "static_cast<std::uint16_t>(";
					output += parameters[ index ];
					output += high ? " >> 16)" : ")";
				}
				output += ");\n";
			}
			output += "    return low | high << 16;\n}\n";
		}

		void write_flush( ir::width type, std::string_view prefix, std::string& output )
		{
			if ( type == ir::width::b16 )
			{
				fill( output, prefix, {},
				    "\nstatic __device__ inline std::uint16_t "
				    "$half_ftz(std::uint16_t a)\n{\n"
				    "    return (a & 0x7c00u) == 0u ? static_cast<std::uint16_t>(a "
				    "& 0x8000u) "
				    ": a;\n}\n" );
				return;
			}
			write_lanes( output, prefix, "half_ftz", 1 );
		}

		// Flushed binary16 multiply and fused multiply-add: the IEEE result is flushed when it
		// is subnormal, or when it is the smallest normal while the exact result (exact in
		// binary32 for products, decided by the binary64 rounding for fma) stays below
		// 2^-14 - 2^-26, the exponent-unbounded rounding threshold.
		enum class flushed_kind : std::uint8_t
		{
			multiply,
			multiply_saturate,
			fused,
			fused_saturate,
			fused_relu,
		};

		template <flushed_kind Kind>
		void write_flushed( ir::width type, std::string_view prefix, std::string& output )
		{
			constexpr std::array<std::string_view, 5> names{ "half_mul_ftz",
			    "half_mul_ftz_sat", "half_fma_ftz", "half_fma_ftz_sat",
			    "half_fma_ftz_relu" };
			constexpr std::array<std::string_view, 5> intrinsics{
			    "__hmul_rn", "__hmul_sat", "__hfma", "__hfma_sat", "__hfma_relu" };
			const auto name = names[ std::to_underlying( Kind ) ];
			const bool fused = Kind >= flushed_kind::fused;
			if ( type == ir::width::b32 )
			{
				write_lanes( output, prefix, name, fused ? 3 : 2 );
				return;
			}
			std::string text = "\nstatic __device__ inline std::uint16_t $";
			text += name;
			text += fused ? "(std::uint16_t a, std::uint16_t b, std::uint16_t c)\n{\n"
			              : "(std::uint16_t a, std::uint16_t b)\n{\n";
			text += "    const __half x = __ushort_as_half($half_ftz(a));\n"
			        "    const __half y = __ushort_as_half($half_ftz(b));\n";
			if ( fused )
			{
				text += "    const __half z = __ushort_as_half($half_ftz(c));\n";
			}
			text += "    const std::uint16_t r = __half_as_ushort(";
			text += intrinsics[ std::to_underlying( Kind ) ];
			text += fused ? "(x, y, z));\n" : "(x, y));\n";
			text += "    if ((r & 0x7c00u) == 0u\n        || ((r & 0x7fffu) == 0x0400u "
			        "&& ";
			text += fused
			    ? "fabs(__fma_rn(static_cast<double>(__half2float(x)), "
			      "static_cast<double>(__half2float(y)), "
			      "static_cast<double>(__half2float(z)))) < 0x1.ffep-15))\n"
			    : "fabsf(__half2float(x) * __half2float(y)) < 0x1.ffep-15f))\n";
			text += "    {\n        return static_cast<std::uint16_t>(r & 0x8000u);\n  "
			        "  }\n"
			        "    return r;\n}\n";
			fill( output, prefix, {}, text );
		}

		constexpr std::array<helper_writer, 5> flushed_writers{
		    write_flushed<flushed_kind::multiply>,
		    write_flushed<flushed_kind::multiply_saturate>,
		    write_flushed<flushed_kind::fused>, write_flushed<flushed_kind::fused_saturate>,
		    write_flushed<flushed_kind::fused_relu> };

		// Extremum of magnitudes carrying the XOR of the operand signs unless it is NaN.
		template <half_format Format, bool Maximum, bool PropagateNan>
		void write_xorsign( ir::width type, std::string_view prefix, std::string& output )
		{
			const auto& names = names_of( Format );
			std::string name = "half_";
			name += Maximum ? "max" : "min";
			name += PropagateNan ? "_nan_xorsign_" : "_xorsign_";
			name += names.suffix;
			if ( type == ir::width::b32 )
			{
				write_lanes( output, prefix, name, 2 );
				return;
			}
			std::string text = "\nstatic __device__ inline std::uint16_t $";
			text += name;
			text += "(std::uint16_t a, std::uint16_t b)\n{\n    const std::uint16_t r "
			        "= ";
			text += names.to_bits;
			text += Maximum ? "(__hmax" : "(__hmin";
			text += PropagateNan ? "_nan(" : "(";
			text += names.from_bits;
			text += "(static_cast<unsigned short>(a & 0x7fffu)), ";
			text += names.from_bits;
			text += "(static_cast<unsigned short>(b & 0x7fffu))));\n    return (r & "
			        "0x7fffu) > ";
			text += names.infinity;
			text += " ? r : static_cast<std::uint16_t>(r | ((a ^ b) & 0x8000u));\n}\n";
			fill( output, prefix, {}, text );
		}

		template <half_format Format>
		constexpr std::array<helper_writer, 4> xorsign_writers{
		    write_xorsign<Format, false, false>, write_xorsign<Format, false, true>,
		    write_xorsign<Format, true, false>, write_xorsign<Format, true, true> };

		// htanh_approx only maps to tanh.approx.bf16 on sm_90 and newer; older targets
		// approximate through binary32 and round differently.
		void write_bfloat16_tangent(
		    ir::width type, std::string_view prefix, std::string& output )
		{
			const bool packed = type == ir::width::b32;
			fill( output, prefix, {},
			    packed ? "\nstatic __device__ inline __nv_bfloat162 $half_tanh_bf16x2("
			             "__nv_bfloat162 x)\n{\n"
			           : "\nstatic __device__ inline __nv_bfloat16 $half_tanh_bf16("
			             "__nv_bfloat16 x)\n{\n" );
			output += "#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900\n"
			          "#error \"tanh.approx.bf16 requires sm_90 or newer\"\n#endif\n";
			output += packed ? "    return h2tanh_approx(x);\n}\n"
			                 : "    return htanh_approx(x);\n}\n";
		}

		template <half_format Format, bool Relu>
		void write_fused_out_of_bounds(
		    ir::width type, std::string_view prefix, std::string& output )
		{
			const bool packed = type == ir::width::b32;
			std::string text = packed ? "\nstatic __device__ inline std::uint32_t $"
			                          : "\nstatic __device__ inline std::uint16_t $";
			text += Relu ? "half_fma_oob_relu_#" : "half_fma_oob_#";
			text += packed
			    ? "x2(std::uint32_t a, std::uint32_t b, std::uint32_t c)\n{\n"
			      "    std::uint32_t d;\n"
			    : "(std::uint16_t a, std::uint16_t b, std::uint16_t c)\n{\n"
			      "    std::uint16_t d;\n";
			text += Relu ? "    asm(\"fma.rn.oob.relu.#" : "    asm(\"fma.rn.oob.#";
			text += packed ? "x2 %0, %1, %2, %3;\" : \"=r\"(d) : \"r\"(a), \"r\"(b), "
			                 "\"r\"(c));\n"
			               : " %0, %1, %2, %3;\" : \"=h\"(d) : \"h\"(a), \"h\"(b), "
			                 "\"h\"(c));\n";
			text += "    return d;\n}\n";
			fill( output, prefix, names_of( Format ).suffix, text );
		}

		template <half_format Format>
		constexpr std::array<helper_writer, 2> out_of_bounds_writers{
		    write_fused_out_of_bounds<Format, false>,
		    write_fused_out_of_bounds<Format, true> };

		bool is_packed( ir::width type )
		{
			return type == ir::width::b32;
		}

		void require_views( context& renderer, half_format format, bool packed )
		{
			require_half_header( renderer, format );
			if ( packed )
			{
				renderer.require_helper( format == half_format::bfloat16
				        ? write_pair_views<half_format::bfloat16>
				        : write_pair_views<half_format::binary16>,
				    ir::width::b32 );
			}
		}

		void require_flush( context& renderer, bool packed )
		{
			renderer.require_helper( write_flush, ir::width::b16 );
			if ( packed )
			{
				renderer.require_helper( write_flush, ir::width::b32 );
			}
		}

		void helper_call( context& renderer, std::string_view name, bool packed )
		{
			auto& output = renderer.output();
			output += renderer.prefix();
			output += name;
			output += packed ? "x2(" : "(";
		}

		void bits( context& renderer, ir::expression_id value, bool flush, bool packed )
		{
			if ( !flush )
			{
				renderer.argument( value );
				return;
			}
			helper_call( renderer, "half_ftz", packed );
			renderer.argument( value );
			renderer.output() += ')';
		}

		void open_view( context& renderer, half_format format, bool packed )
		{
			auto& output = renderer.output();
			if ( packed )
			{
				output += renderer.prefix();
				output += names_of( format ).suffix;
				output += "x2(";
				return;
			}
			output += names_of( format ).from_bits;
			output += '(';
		}

		void open_bits( context& renderer, half_format format, bool packed )
		{
			auto& output = renderer.output();
			if ( packed )
			{
				output += renderer.prefix();
				output += names_of( format ).suffix;
				output += "x2_bits(";
				return;
			}
			output += names_of( format ).to_bits;
			output += '(';
		}

		void view( context& renderer, ir::expression_id value, half_format format,
		    bool flush, bool packed )
		{
			open_view( renderer, format, packed );
			bits( renderer, value, flush, packed );
			renderer.output() += ')';
		}

		void intrinsic_call( context& renderer, std::string_view name, half_format format,
		    bool packed, bool flush_operands, bool flush_result,
		    std::initializer_list<ir::expression_id> operands )
		{
			require_views( renderer, format, packed );
			if ( flush_operands || flush_result )
			{
				require_flush( renderer, packed );
			}
			auto& output = renderer.output();
			if ( flush_result )
			{
				helper_call( renderer, "half_ftz", packed );
			}
			open_bits( renderer, format, packed );
			output += name;
			output += '(';
			bool first = true;
			for ( const auto operand : operands )
			{
				output += first ? "" : ", ";
				first = false;
				view( renderer, operand, format, flush_operands, packed );
			}
			output += "))";
			if ( flush_result )
			{
				output += ')';
			}
		}

		void bits_call( context& renderer, std::string_view name, bool packed,
		    std::initializer_list<ir::expression_id> operands )
		{
			auto& output = renderer.output();
			helper_call( renderer, name, packed );
			bool first = true;
			for ( const auto operand : operands )
			{
				output += first ? "" : ", ";
				first = false;
				renderer.argument( operand );
			}
			output += ')';
		}
	}

	void require_half_header( context& renderer, ir::half_format format )
	{
		renderer.require_helper(
		    format == half_format::bfloat16 ? write_bfloat16_header : write_binary16_header,
		    ir::width::b16 );
	}

	void emit( context& renderer, const ir::half_arithmetic& operation, ir::width type )
	{
		const bool packed = is_packed( type );
		const auto index = std::to_underlying( operation.operation );
		if ( operation.flush_subnormals
		    && operation.operation == ir::half_operation::multiply )
		{
			require_views( renderer, operation.format, false );
			require_flush( renderer, false );
			const auto writer = flushed_writers[ operation.saturate ? 1 : 0 ];
			renderer.require_helper( writer, ir::width::b16 );
			if ( packed )
			{
				renderer.require_helper( writer, ir::width::b32 );
			}
			bits_call( renderer,
			    operation.saturate ? "half_mul_ftz_sat" : "half_mul_ftz", packed,
			    { operation.left, operation.right } );
			return;
		}
		constexpr std::array<std::string_view, 3> names{ "__hadd", "__hsub", "__hmul" };
		std::string name( names[ index ] );
		name += packed ? "2" : "";
		name += operation.saturate ? "_sat" : "_rn";
		intrinsic_call( renderer, name, operation.format, packed,
		    operation.flush_subnormals, operation.flush_subnormals,
		    { operation.left, operation.right } );
	}

	void emit( context& renderer, const ir::half_fused_multiply_add& operation, ir::width type )
	{
		const bool packed = is_packed( type );
		if ( operation.out_of_bounds )
		{
			const bool bfloat = operation.format == half_format::bfloat16;
			const auto writer = (bfloat
			        ? out_of_bounds_writers<half_format::bfloat16>
			        : out_of_bounds_writers<half_format::binary16>)[operation.relu ? 1
			                                                                       : 0];
			renderer.require_helper( writer, type );
			std::string name = operation.relu ? "half_fma_oob_relu_" : "half_fma_oob_";
			name += bfloat ? "bf16" : "f16";
			bits_call( renderer, name, packed,
			    { operation.left, operation.right, operation.addend } );
			return;
		}
		if ( operation.flush_subnormals )
		{
			require_views( renderer, operation.format, false );
			require_flush( renderer, false );
			const auto kind = operation.relu ? flushed_kind::fused_relu
			    : operation.saturate         ? flushed_kind::fused_saturate
			                                 : flushed_kind::fused;
			const auto writer = flushed_writers[ std::to_underlying( kind ) ];
			renderer.require_helper( writer, ir::width::b16 );
			if ( packed )
			{
				renderer.require_helper( writer, ir::width::b32 );
			}
			bits_call( renderer,
			    operation.relu           ? "half_fma_ftz_relu"
			        : operation.saturate ? "half_fma_ftz_sat"
			                             : "half_fma_ftz",
			    packed, { operation.left, operation.right, operation.addend } );
			return;
		}
		std::string name = packed ? "__hfma2" : "__hfma";
		name += operation.relu ? "_relu" : operation.saturate ? "_sat" : "";
		intrinsic_call( renderer, name, operation.format, packed, false, false,
		    { operation.left, operation.right, operation.addend } );
	}

	void emit( context& renderer, const ir::half_unary& operation, ir::width type )
	{
		const bool packed = is_packed( type );
		switch ( operation.function )
		{
		case ir::half_function::negate:
			intrinsic_call( renderer, packed ? "__hneg2" : "__hneg", operation.format,
			    packed, operation.flush_subnormals, false, { operation.value } );
			return;
		case ir::half_function::absolute:
			intrinsic_call( renderer, packed ? "__habs2" : "__habs", operation.format,
			    packed, operation.flush_subnormals, false, { operation.value } );
			return;
		case ir::half_function::hyperbolic_tangent:
			if ( operation.format == half_format::bfloat16 )
			{
				require_views( renderer, operation.format, packed );
				renderer.require_helper( write_bfloat16_tangent, type );
				std::string name( renderer.prefix() );
				name += packed ? "half_tanh_bf16x2" : "half_tanh_bf16";
				intrinsic_call( renderer, name, operation.format, packed, false,
				    false, { operation.value } );
				return;
			}
			intrinsic_call( renderer, packed ? "h2tanh_approx" : "htanh_approx",
			    operation.format, packed, false, false, { operation.value } );
			return;
		}
		std::unreachable();
	}

	void emit( context& renderer, const ir::half_extremum& operation, ir::width type )
	{
		const bool packed = is_packed( type );
		if ( operation.xor_sign_absolute )
		{
			require_views( renderer, operation.format, false );
			const auto index
			    = ( operation.maximum ? 2 : 0 ) + ( operation.propagate_nan ? 1 : 0 );
			const auto writer = operation.format == half_format::bfloat16
			    ? xorsign_writers<half_format::bfloat16>[ index ]
			    : xorsign_writers<half_format::binary16>[ index ];
			renderer.require_helper( writer, ir::width::b16 );
			if ( packed )
			{
				renderer.require_helper( writer, ir::width::b32 );
			}
			if ( operation.flush_subnormals )
			{
				require_flush( renderer, packed );
			}
			std::string name = "half_";
			name += operation.maximum ? "max" : "min";
			name += operation.propagate_nan ? "_nan_xorsign_" : "_xorsign_";
			name += names_of( operation.format ).suffix;
			auto& output = renderer.output();
			helper_call( renderer, name, packed );
			bits( renderer, operation.left, operation.flush_subnormals, packed );
			output += ", ";
			bits( renderer, operation.right, operation.flush_subnormals, packed );
			output += ')';
			return;
		}
		std::string name = operation.maximum ? "__hmax" : "__hmin";
		name += packed ? "2" : "";
		name += operation.propagate_nan ? "_nan" : "";
		intrinsic_call( renderer, name, operation.format, packed,
		    operation.flush_subnormals, false, { operation.left, operation.right } );
	}

	void emit( context& renderer, const ir::half_compare& operation, ir::width )
	{
		constexpr std::array<std::string_view, 12> names{ "__heq", "__hne", "__hlt",
		    "__hle", "__hgt", "__hge", "__hequ", "__hneu", "__hltu", "__hleu", "__hgtu",
		    "__hgeu" };
		require_views( renderer, operation.format, false );
		const bool flush = operation.flush_subnormals;
		if ( flush )
		{
			require_flush( renderer, false );
		}
		auto& output = renderer.output();
		const auto relation = operation.relation;
		if ( relation == ir::float_comparison::num
		    || relation == ir::float_comparison::nan )
		{
			const bool number = relation == ir::float_comparison::num;
			output += number ? "!__hisnan(" : "__hisnan(";
			view( renderer, operation.left, operation.format, flush, false );
			output += number ? ") && !__hisnan(" : ") || __hisnan(";
			view( renderer, operation.right, operation.format, flush, false );
			output += ')';
			return;
		}
		output += names[ std::to_underlying( relation ) ];
		output += '(';
		view( renderer, operation.left, operation.format, flush, false );
		output += ", ";
		view( renderer, operation.right, operation.format, flush, false );
		output += ')';
	}
}
