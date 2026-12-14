#include <kerneldec/cuda/emit.hh>
#include <kerneldec/ptx/lift.hh>
#include <kerneldec/ptx/module.hh>

#include <gtest/gtest.h>

#include <string>
#include <string_view>
#include <utility>
#include <variant>

namespace kerneldec
{
	namespace
	{
		constexpr std::string_view registers
		    = ".reg .b32 %a, %b, %c, %d; .reg .b64 %x, %y, %z; "
		      ".reg .pred %p; .reg .b16 %h;\n";

		std::string module_text( std::string_view body, std::string_view version = "9.5",
		    std::string_view target = "sm_80" )
		{
			return ".version " + std::string( version ) + "\n.target "
			    + std::string( target )
			    + "\n.address_size 64\n.visible .entry kernel(.param .u32 n)\n{\n"
			    + std::string( registers ) + std::string( body ) + "\n}\n";
		}

		void expect_span( const diagnostic& error, const std::string& text,
		    std::string_view body, std::string_view offending, std::string_view message )
		{
			EXPECT_EQ( error.message, message );
			const auto offset = text.find( offending, text.find( body ) );
			ASSERT_NE( offset, std::string::npos );
			EXPECT_EQ( error.span.offset, offset );
			EXPECT_EQ( error.span.length, offending.size() );
		}

		void expect_parse_error(
		    std::string_view body, std::string_view offending, std::string_view message )
		{
			SCOPED_TRACE( body );
			const auto text = module_text( body );
			const auto parsed = ptx::parse_module( text );
			ASSERT_FALSE( parsed ) << text;
			expect_span( parsed.error(), text, body, offending, message );
		}

		void expect_lift_error( std::string_view body, std::string_view offending,
		    std::string_view message, std::string_view version = "9.5",
		    std::string_view target = "sm_80" )
		{
			SCOPED_TRACE( body );
			const auto text = module_text( body, version, target );
			const auto parsed = ptx::parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message << "\n" << text;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_FALSE( lifted ) << text;
			expect_span( lifted.error(), text, body, offending, message );
		}

		ir::kernel lift_kernel( std::string_view body, std::string_view version = "9.5",
		    std::string_view target = "sm_80" )
		{
			const auto parsed
			    = ptx::parse_module( module_text( body, version, target ) );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			return std::move( lifted->kernels.front() );
		}

		std::string emit( std::string_view body, std::string_view target = "sm_80",
		    cuda::emit_options options = {} )
		{
			const auto parsed = ptx::parse_module( module_text( body, "9.5", target ) );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			const auto emitted = cuda::emit_cuda( *lifted, options );
			EXPECT_TRUE( emitted ) << emitted.error().message;
			return *emitted;
		}

		std::string emit_parameters( std::string_view parameters, std::string_view body,
		    cuda::emit_options options = {} )
		{
			const auto text = ".version 9.5\n.target sm_80\n.address_size 64\n"
			                  ".visible .entry kernel("
			    + std::string( parameters ) + ")\n{\n" + std::string( registers )
			    + std::string( body ) + "\n}\n";
			const auto parsed = ptx::parse_module( text );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			const auto emitted = cuda::emit_cuda( *lifted, options );
			EXPECT_TRUE( emitted ) << emitted.error().message;
			return *emitted;
		}

		void expect_contains( std::string_view output, std::string_view expected )
		{
			EXPECT_NE( output.find( expected ), std::string_view::npos )
			    << expected << "\nin:\n"
			    << output;
		}

		template <typename Node>
		const Node& node( const ir::kernel& kernel, ir::expression_id id )
		{
			const auto* value
			    = std::get_if<Node>( &kernel.expressions.at( id.index ).operation );
			EXPECT_NE( value, nullptr );
			return *value;
		}

		ir::expression_id assigned( const ir::kernel& kernel )
		{
			return std::get<ir::assign>( kernel.statements.back().operation ).value;
		}

		TEST( FloatArithmeticDecode, RejectsMissingAndUnsupportedModifiersAtTheirSpans )
		{
			expect_parse_error( "fma.f32 %a, %b, %c, %d;", "fma.f32",
			    "expected rounding modifier in 'fma.f32'" );
			expect_parse_error(
			    "div.full.rn.f32 %a, %b, %c;", ".rn", "unsupported modifier '.rn'" );
			expect_parse_error(
			    "tanh.approx.ftz.f32 %a, %b;", ".ftz", "unsupported modifier '.ftz'" );
			expect_parse_error( "sin.approx.2pi.f32 %a, %b;", "sin.approx.2pi.f32",
			    "expected '.ftz' modifier in 'sin.approx.2pi.f32'" );
			expect_parse_error( "cos.approx.ftz.2pi.f32 %a, %b;", ".2pi",
			    "unsupported modifier '.2pi'" );
			expect_parse_error( "ex2.f32 %a, %b;", "ex2.f32",
			    "expected approximation modifier in 'ex2.f32'" );
			expect_parse_error( "min.xorsign.f32 %a, %b, %c;", "min.xorsign.f32",
			    "expected '.abs' modifier in 'min.xorsign.f32'" );
			expect_parse_error(
			    "max.abs.f32 %a, %b, %c;", ".abs", "unsupported modifier '.abs'" );
			expect_parse_error(
			    "add.ftz.rn.f32 %a, %b, %c;", ".rn", "unsupported modifier '.rn'" );
			expect_parse_error(
			    "testp.f32 %p, %a;", "testp.f32", "expected property in 'testp.f32'" );
			expect_parse_error(
			    "testp.nan.f32 %p, %a;", ".nan", "unsupported modifier '.nan'" );
			expect_parse_error( "min.f32x2 %x, %y, %z;", ".f32x2",
			    "'min' does not support type .f32x2" );
			expect_parse_error( "mad.rn.f32x2 %x, %y, %z, %x;", ".f32x2",
			    "'mad' does not support type .f32x2" );
			expect_parse_error(
			    "add.rn.sat.f32x2 %x, %y, %z;", ".sat", "unsupported modifier '.sat'" );
			expect_parse_error( "min.xorsign.abs.f32 %a, %b, %c, %d;", ".xorsign",
			    "unsupported modifier '.xorsign'" );
		}

		TEST( FloatArithmeticLift, EnforcesTypesVersionsTargetsAndOperands )
		{
			expect_lift_error( "add.ftz.f64 %x, %y, %z;", "add.ftz.f64",
			    "'add.ftz.f64' does not support type .f64" );
			expect_lift_error( "mul.rn.sat.f64 %x, %y, %z;", "mul.rn.sat.f64",
			    "'mul.rn.sat.f64' does not support type .f64" );
			expect_lift_error( "fma.rn.ftz.bf16 %h, %h, %h, %h;", "fma.rn.ftz.bf16",
			    "'fma.rn.ftz.bf16' does not support type .bf16" );
			expect_lift_error( "copysign.f16 %h, %h, %h;", "copysign.f16",
			    "'copysign.f16' does not support type .f16" );
			expect_lift_error( "sin.approx.f64 %x, %y;", "sin.approx.f64",
			    "'sin.approx.f64' does not support type .f64" );
			expect_lift_error( "fma.rn.f32 %a, %b, %c, %d;", "fma.rn.f32",
			    "'fma.rn.f32' requires sm_20 or newer", "9.5", "sm_13" );
			expect_lift_error( "add.f32 %a, %b, %c;", "add.f32",
			    "'add.f32' requires sm_20 or newer", "9.5", "sm_13" );
			expect_lift_error( "add.rm.ftz.f32 %a, %b, %c;", "add.rm.ftz.f32",
			    "'add.rm.ftz.f32' requires sm_20 or newer", "9.5", "sm_13" );
			expect_lift_error( "div.rz.f64 %x, %y, %z;", "div.rz.f64",
			    "'div.rz.f64' requires sm_20 or newer", "9.5", "sm_13" );
			expect_lift_error( "min.NaN.f32 %a, %b, %c;", "min.NaN.f32",
			    "'min.NaN.f32' requires PTX 7.0 or newer", "6.5", "sm_75" );
			expect_lift_error( "max.NaN.f32 %a, %b, %c;", "max.NaN.f32",
			    "'max.NaN.f32' requires sm_80 or newer", "9.5", "sm_75" );
			expect_lift_error( "tanh.approx.f32 %a, %b;", "tanh.approx.f32",
			    "'tanh.approx.f32' requires sm_75 or newer", "9.5", "sm_70" );
			expect_lift_error( "min.xorsign.abs.f64 %x, %y, %z;", "min.xorsign.abs.f64",
			    "'min.xorsign.abs.f64' does not support type .f64" );
			expect_lift_error( "max.xorsign.abs.f32 %a, %b, %c;", "max.xorsign.abs.f32",
			    "'max.xorsign.abs.f32' requires sm_86 or newer" );
			expect_lift_error( "min.NaN.xorsign.abs.f32 %a, %b, %c;",
			    "min.NaN.xorsign.abs.f32",
			    "'min.NaN.xorsign.abs.f32' requires PTX 7.2 or newer", "7.1", "sm_86" );
			expect_lift_error( "cos.approx.2pi.ftz.f32 %a, %b;",
			    "cos.approx.2pi.ftz.f32",
			    "'cos.approx.2pi.ftz.f32' requires PTX 9.5 or newer", "9.4", "sm_80" );
			expect_lift_error( "rcp.approx.f32 %a, %b;", "rcp.approx.f32",
			    "'rcp.approx.f32' requires sm_20 or newer", "9.5", "sm_13" );
			expect_lift_error(
			    "testp.normal.f32 %a, %b;", "%a", "expected a .pred register" );
			expect_lift_error( "add.rn.f64 %x, %a, %y;", "%a",
			    "expected a 64-bit floating-point or bit-size register" );
			expect_lift_error( "add.rn.f32 %a, %b, 1;", "1",
			    "integer literals cannot be used as floating-point operands" );
			lift_kernel( "add.ftz.f32 %a, %b, %c;", "9.5", "sm_13" );
			lift_kernel( "add.rn.f64 %x, %y, %z;", "9.5", "sm_13" );
			lift_kernel( "sin.approx.2pi.ftz.f32 %a, %b; div.full.ftz.f32 %a, %b, %c;",
			    "9.5", "sm_13" );
			lift_kernel(
			    "rcp.approx.f32 %a, %b; div.full.f32 %a, %b, %c;", "2.3", "sm_20" );
		}

		TEST( FloatArithmeticLift, LowersModifiersToExplicitNodes )
		{
			{
				const auto kernel = lift_kernel( "add.rz.ftz.sat.f32 %a, %b, %c;" );
				const auto& saturated
				    = node<ir::float_saturate>( kernel, assigned( kernel ) );
				const auto& sum = node<ir::float_binary>( kernel, saturated.value );
				EXPECT_EQ( sum.operation, ir::float_binary_operation::add );
				EXPECT_EQ( sum.rounding, ir::float_rounding::toward_zero );
				EXPECT_TRUE( sum.flush_subnormals );
			}
			{
				const auto kernel = lift_kernel( "sub.f32 %a, %b, %c;" );
				const auto& difference
				    = node<ir::float_binary>( kernel, assigned( kernel ) );
				EXPECT_EQ(
				    difference.operation, ir::float_binary_operation::subtract );
				EXPECT_EQ( difference.rounding, ir::float_rounding::nearest_even );
				EXPECT_FALSE( difference.flush_subnormals );
			}
			{
				const auto kernel = lift_kernel( "mad.rm.f64 %x, %y, %z, %x;" );
				const auto& fused = node<ir::float_fused_multiply_add>(
				    kernel, assigned( kernel ) );
				EXPECT_EQ( fused.rounding, ir::float_rounding::toward_negative );
				EXPECT_EQ( kernel.expressions.at( assigned( kernel ).index ).type,
				    ir::width::b64 );
			}
			{
				const auto kernel = lift_kernel( "max.ftz.NaN.f32 %a, %b, %c;" );
				const auto& extremum
				    = node<ir::float_extremum>( kernel, assigned( kernel ) );
				EXPECT_TRUE( extremum.maximum );
				EXPECT_TRUE( extremum.propagate_nan );
				EXPECT_TRUE( extremum.flush_subnormals );
			}
			{
				const auto kernel = lift_kernel( "lg2.approx.f32 %a, %b;" );
				EXPECT_EQ( node<ir::float_approximate>( kernel, assigned( kernel ) )
				               .function,
				    ir::float_function::base2_logarithm );
			}
			{
				const auto kernel = lift_kernel( "cos.approx.2pi.ftz.f32 %a, %b;" );
				const auto& cosine
				    = node<ir::float_approximate>( kernel, assigned( kernel ) );
				EXPECT_EQ( cosine.function, ir::float_function::cosine_cycles );
				EXPECT_TRUE( cosine.flush_subnormals );
			}
			{
				const auto kernel = lift_kernel( "rcp.approx.ftz.f32 %a, %b;" );
				const auto& reciprocal
				    = node<ir::float_approximate>( kernel, assigned( kernel ) );
				EXPECT_EQ( reciprocal.function, ir::float_function::reciprocal );
				EXPECT_TRUE( reciprocal.flush_subnormals );
			}
			{
				const auto kernel = lift_kernel( "div.full.ftz.f32 %a, %b, %c;" );
				const auto& quotient = node<ir::float_approximate_divide>(
				    kernel, assigned( kernel ) );
				EXPECT_TRUE( quotient.full_range );
				EXPECT_TRUE( quotient.flush_subnormals );
			}
			{
				const auto kernel = lift_kernel(
				    "min.ftz.xorsign.abs.f32 %a, %b, %c;", "9.5", "sm_86" );
				const auto& extremum
				    = node<ir::float_extremum>( kernel, assigned( kernel ) );
				EXPECT_FALSE( extremum.maximum );
				EXPECT_TRUE( extremum.flush_subnormals );
				EXPECT_TRUE( extremum.xor_sign_absolute );
			}
			{
				const auto kernel = lift_kernel( "copysign.f32 %a, %b, %c;" );
				node<ir::bitwise_or>( kernel, assigned( kernel ) );
			}
			{
				const auto kernel = lift_kernel( "testp.subnormal.f64 %p, %x;" );
				const auto& test = node<ir::compare>( kernel, assigned( kernel ) );
				EXPECT_EQ( test.relation, ir::comparison::ult );
			}
		}

		TEST( FloatArithmeticRoute, KeepsIntegerFormsInTheIntegerFamily )
		{
			const auto kernel
			    = lift_kernel( "add.s32 %a, %b, %c; min.u32 %a, %b, %c;" );
			node<ir::add>( kernel,
			    std::get<ir::assign>( kernel.statements.front().operation ).value );
			EXPECT_TRUE(
			    ptx::parse_module( module_text( "mad.hi.f32 %a, %b, %c, %d;" ) ) );
		}

		TEST( FloatArithmeticRender, UsesRoundedIntrinsicsAndExactHelpers )
		{
			expect_contains( emit( "add.rn.f32 %a, %b, %c;" ),
			    "kd_r0 = kd_fp_bits(__fadd_rn(kd_fp_f32(kd_r1), kd_fp_f32(kd_r2)));" );
			expect_contains( emit( "add.rn.f32 %a, %b, 0f3F800000;" ),
			    "__fadd_rn(kd_fp_f32(kd_r1), kd_fp_f32(std::uint32_t{1065353216u}))" );
			const auto wide = emit( "fma.rm.f64 %x, %y, %z, %x;" );
			expect_contains( wide,
			    "kd_r4 = kd_fp_bits(__fma_rd(kd_fp_f64(kd_r5), kd_fp_f64(kd_r6), "
			    "kd_fp_f64(kd_r4)));" );
			expect_contains( wide, "memcpy(&value, &x, sizeof(value));" );
			const auto flushed = emit( "mul.rp.ftz.sat.f32 %a, %b, %c;" );
			expect_contains(
			    flushed, "kd_r0 = kd_fp_sat(kd_fp_fmul_ru_ftz(kd_r1, kd_r2));" );
			expect_contains( flushed, "__fmul_ru(__fmul_rn(x, 0x1p24f), y)" );
			expect_contains(
			    emit( "rcp.rz.ftz.f32 %a, %b;" ), "__frcp_rz(__fmul_rn(x, 0x1p-24f))" );
			expect_contains(
			    emit( "sqrt.rn.f64 %x, %y;" ), "__dsqrt_rn(kd_fp_f64(kd_r5))" );
			expect_contains( emit( "div.approx.f32 %a, %b, %c;" ),
			    "__fdividef(kd_fp_f32(kd_r1), kd_fp_f32(kd_r2))" );
			expect_contains(
			    emit( "ex2.approx.f32 %a, %b;" ), "exp2f(kd_fp_f32(kd_r1))" );
			expect_contains(
			    emit( "rsqrt.approx.f64 %x, %y;" ), "rsqrt(kd_fp_f64(kd_r5))" );
			expect_contains( emit( "min.f32 %a, %b, %c;" ),
			    "kd_fp_bits(fminf(kd_fp_f32(kd_r1), kd_fp_f32(kd_r2)))" );
			expect_contains( emit( "max.f64 %x, %y, %z;" ),
			    "kd_fp_bits(fmax(kd_fp_f64(kd_r5), kd_fp_f64(kd_r6)))" );
			const auto nan = emit( "min.NaN.f32 %a, %b, %c;" );
			expect_contains( nan, "kd_r0 = kd_fp_fmin_nan(kd_r1, kd_r2);" );
			expect_contains( nan, "return 0x7fffffffu;" );
			expect_contains( emit( "neg.f32 %a, %b;" ), "kd_r0 = kd_fp_neg32(kd_r1);" );
			expect_contains(
			    emit( "abs.ftz.f32 %a, %b;" ), "kd_r0 = kd_fp_abs32_ftz(kd_r1);" );
			expect_contains(
			    emit( "abs.f64 %x, %y;" ), "return x | 0x0008000000000000ull;" );
			const auto sine = emit( "sin.approx.ftz.f32 %a, %b;" );
			expect_contains( sine, "kd_r0 = kd_fp_sin_approx_ftz(kd_r1);" );
			expect_contains( sine, "kd_fp_bits(__sinf(x))" );
			expect_contains(
			    emit( "ex2.approx.ftz.f32 %a, %b;" ), "kd_fp_bits(exp2f(x))" );
			expect_contains( emit( "sin.approx.2pi.ftz.f32 %a, %b;" ),
			    "kd_r0 = kd_fp_bits(__sin2pif(kd_fp_f32(kd_r1)));" );
			const auto reciprocal = emit( "rcp.approx.f32 %a, %b;" );
			expect_contains(
			    reciprocal, "kd_r0 = kd_fp_bits(kd_fp_rcp_approx(kd_fp_f32(kd_r1)));" );
			expect_contains( reciprocal,
			    "return __fmul_rn(__fdividef(1.0f, __fmul_rn(x, 0.25f)), 0.25f);" );
			expect_contains( emit( "rcp.approx.ftz.f32 %a, %b;" ),
			    "kd_fp_bits(__fdividef(1.0f, x))" );
			const auto quotient = emit( "div.approx.ftz.f32 %a, %b, %c;" );
			expect_contains( quotient, "kd_r0 = kd_fp_div_approx_ftz(kd_r1, kd_r2);" );
			expect_contains( quotient, "__fdividef(__fmul_rn(x, 0x1p24f), y)" );
			expect_contains( emit( "div.full.f32 %a, %b, %c;" ),
			    "kd_r0 = kd_fp_bits(kd_fp_div_full(kd_fp_f32(kd_r1), "
			    "kd_fp_f32(kd_r2)));" );
			const auto full = emit( "div.full.ftz.f32 %a, %b, %c;" );
			expect_contains( full, "kd_r0 = kd_fp_div_full_ftz(kd_r1, kd_r2);" );
			expect_contains( full, "kd_fp_div_full(__fmul_rn(x, 0x1p24f), y)" );
			const auto magnitude
			    = emit( "max.NaN.xorsign.abs.f32 %a, %b, %c;", "sm_86" );
			expect_contains(
			    magnitude, "kd_r0 = kd_fp_fmax_nan_xorsign_abs(kd_r1, kd_r2);" );
			expect_contains( magnitude,
			    "return kd_fp_bits(fmaxf(fabsf(kd_fp_f32(x)), fabsf(kd_fp_f32(y)))) | "
			    "((x ^ y) & 0x80000000u);" );
		}

		TEST( FloatArithmeticRender, ReadableFoldsRoundedOperationsWithoutBitViews )
		{
			const auto output = emit( "mov.b32 %d, 0x3f800000;\n"
			                          "add.rp.f32 %a, %d, 0f80000000;\n"
			                          "mul.rz.f32 %b, %a, 0f3F000000;\n"
			                          "fma.rm.f32 %c, %b, %d, 0f00000000;\n",
			    "sm_80", { .readable = true } );
			expect_contains( output,
			    "float c = __fmaf_rd(__fmul_rz(__fadd_ru(1.0f, -0.0f), 0.5f), "
			    "1.0f, 0.0f);" );
			EXPECT_FALSE( output.contains( "kd_fp_" ) ) << output;
		}

		TEST( FloatArithmeticRender, ReadableKeepsLongChainsNativeAcrossLineBreaks )
		{
			std::string body = ".reg .b32 %part<17>;\n"
			                   "add.rn.f32 %part0, 0f3F800000, 0f3F800000;\n";
			for ( int index = 1; index <= 16; ++index )
			{
				body += "mul.rp.f32 %part" + std::to_string( index ) + ", %part"
				    + std::to_string( index - 1 ) + ", 0f3F000000;\n";
			}
			const auto output = emit( body, "sm_80", { .readable = true } );
			expect_contains( output, "float part16 = __fmul_ru(" );
			expect_contains( output, "__fmul_ru(part" );
			expect_contains( output, "__fadd_rn(1.0f, 1.0f)" );
			EXPECT_FALSE( output.contains( "kd_fp_" ) ) << output;
			std::size_t count = 0;
			for ( auto pos = output.find( "__fmul_ru(" ); pos != std::string::npos;
			    pos = output.find( "__fmul_ru(", pos + 1 ) )
			{
				++count;
			}
			EXPECT_EQ( count, 16u ) << output;
		}

		TEST( FloatArithmeticRender, ReadablePreservesBitsAndPredicatedUpdates )
		{
			const auto output = emit( "mov.b32 %a, 0x80000000;\n"
			                          "@%p add.rn.f32 %a, %a, 0f3F800000;\n"
			                          "mul.rm.f32 %b, %a, %a;\n"
			                          "xor.b32 %c, %a, %b;\n"
			                          "add.rn.ftz.f32 %d, %a, %c;\n",
			    "sm_80", { .readable = true } );
			expect_contains( output, "float a = -0.0f;" );
			expect_contains( output, "if (p) a = __fadd_rn(a, 1.0f);" );
			expect_contains( output, "kd_fp_bits(__fmul_rd(a, a))" );
			expect_contains( output, "kd_fp_fadd_rn_ftz(kd_fp_bits(a)," );
		}

		TEST( FloatArithmeticRender, ReadableKeepsExceptionalEncodingsAndDoubleWidth )
		{
			const auto output
			    = emit( "add.rn.f64 %x, 0d8000000000000000, 0d3FF0000000000000;\n"
			            "fma.rz.f64 %y, %x, %x, 0d7FF0000000000001;\n"
			            "add.rn.f32 %a, 0f00000001, 0f7F800000;\n",
			        "sm_80", { .readable = true } );
			expect_contains( output, "double x = __dadd_rn(-0.0, 1.0);" );
			expect_contains( output,
			    "double y = __fma_rz(x, x, "
			    "kd_fp_f64(std::uint64_t{9218868437227405313ull}));" );
			expect_contains( output,
			    "__fadd_rn(kd_fp_f32(std::uint32_t{1u}), "
			    "kd_fp_f32(std::uint32_t{2139095040u}))" );
		}

		TEST( FloatArithmeticRender, ReadableReturnsTheBitsOfNativeFunctionResults )
		{
			const auto parsed
			    = ptx::parse_module( ".version 9.5\n.target sm_80\n.address_size 64\n"
			                         ".func (.reg .b32 result) f(.reg .b32 n) {\n"
			                         ".reg .pred %p;\n"
			                         "add.rn.f32 result, 0f3F800000, 0f00000000;\n"
			                         "setp.eq.u32 %p, n, 0;\n@%p ret;\n"
			                         "mul.rz.f32 result, result, 0f3F000000;\nret;\n}\n"
			                         ".visible .entry kernel() { ret; }\n" );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto output = cuda::emit_cuda( *lifted, { .readable = true } );
			ASSERT_TRUE( output ) << output.error().message;
			expect_contains( *output, " = __fadd_rn(1.0f, 0.0f);" );
			expect_contains( *output, "return kd_fp_bits(" );
			expect_contains( *output, "__fmul_rz(" );
			EXPECT_FALSE( output->contains( "__fmul_rz(kd_fp_f32(" ) ) << *output;
		}

		TEST( FloatArithmeticRender, ReadableRejectsMixedIntegerAndImplicitWrites )
		{
			const auto output = emit( "add.rn.f32 %a, 0f3F800000, 0f00000000;\n"
			                          "@%p add.u32 %a, %a, 1;\n"
			                          "mul.rn.f32 %b, %a, %a;\n"
			                          "activemask.b32 %b;\n",
			    "sm_80", { .readable = true } );
			expect_contains( output, "std::uint32_t a = kd_fp_bits(__fadd_rn(" );
			expect_contains( output, "std::uint32_t b = kd_fp_bits(__fmul_rn(" );
			expect_contains( output, "kd_fp_f32(a)" );
		}

		TEST( FloatArithmeticLift, LowersThreeInputExtremaAsTwoSteps )
		{
			lift_kernel( "min.f32 %a, %b, %c, %d;", "8.8", "sm_100" );
			expect_lift_error( "max.NaN.f32 %a, %b, %c, %d;", "max.NaN.f32",
			    "'max.NaN.f32' requires PTX 8.8 or newer", "8.7", "sm_100" );
			expect_lift_error( "min.abs.f32 %a, %b, %c, %d;", "min.abs.f32",
			    "'min.abs.f32' requires sm_100 or newer", "9.5", "sm_90" );
			expect_lift_error( "min.f64 %x, %y, %z, %x;", "min.f64",
			    "'min.f64' does not support type .f64", "9.5", "sm_100" );
			const auto kernel = lift_kernel(
			    "max.ftz.abs.f32 %a, %b, %c, 0f3F800000;", "9.5", "sm_100" );
			const auto& outer = node<ir::float_extremum>( kernel, assigned( kernel ) );
			EXPECT_TRUE( outer.maximum );
			EXPECT_TRUE( outer.flush_subnormals );
			EXPECT_FALSE( outer.xor_sign_absolute );
			const auto& inner = node<ir::float_extremum>( kernel, outer.left );
			node<ir::float_absolute>( kernel, inner.left );
			node<ir::float_absolute>( kernel, inner.right );
			node<ir::float_absolute>( kernel, outer.right );
			expect_contains( emit( "min.f32 %a, %b, %c, %d;", "sm_100" ),
			    "kd_r0 = kd_fp_bits(fminf(kd_fp_f32(kd_fp_bits(fminf(kd_fp_f32(kd_r1), "
			    "kd_fp_f32(kd_r2)))), kd_fp_f32(kd_r3)));" );
		}

		TEST( FloatArithmeticLift, LowersPairsAndRequiresBitRegisters )
		{
			lift_kernel( "fma.rn.f32x2 %x, %y, %z, %x;", "8.6", "sm_100" );
			expect_lift_error( "add.f32x2 %x, %y, %z;", "add.f32x2",
			    "'add.f32x2' requires PTX 8.6 or newer", "8.5", "sm_90" );
			expect_lift_error( "mul.rz.ftz.f32x2 %x, %y, %z;", "mul.rz.ftz.f32x2",
			    "'mul.rz.ftz.f32x2' requires sm_100 or newer", "9.5", "sm_90" );
			const std::string_view literal = "sub.f32x2 %x, %y, 5;";
			const auto text = module_text( literal, "9.5", "sm_100" );
			const auto lifted = ptx::lift( *ptx::parse_module( text ) );
			ASSERT_FALSE( lifted );
			expect_span(
			    lifted.error(), text, literal, "5", "expected a .b64 register" );
			const auto kernel
			    = lift_kernel( "sub.rm.ftz.f32x2 %x, %y, %z;", "9.5", "sm_100" );
			const auto& difference
			    = node<ir::float_pair_binary>( kernel, assigned( kernel ) );
			EXPECT_EQ( difference.operation, ir::float_binary_operation::subtract );
			EXPECT_EQ( difference.rounding, ir::float_rounding::toward_negative );
			EXPECT_TRUE( difference.flush_subnormals );
		}

		TEST( FloatArithmeticRender, RendersPairsWithSm100IntrinsicsAndLaneHelpers )
		{
			expect_contains( emit( "add.f32x2 %x, %y, %z;", "sm_100" ),
			    "kd_r4 = kd_fp_bits2(__fadd2_rn(kd_fp_f32x2(kd_r5), "
			    "kd_fp_f32x2(kd_r6)));" );
			expect_contains( emit( "mul.rp.f32x2 %x, %y, %z;", "sm_100" ),
			    "kd_r4 = kd_fp_bits2(__fmul2_ru(kd_fp_f32x2(kd_r5), "
			    "kd_fp_f32x2(kd_r6)));" );
			expect_contains( emit( "fma.rz.f32x2 %x, %y, %z, %x;", "sm_100" ),
			    "kd_r4 = kd_fp_bits2(__ffma2_rz(kd_fp_f32x2(kd_r5), "
			    "kd_fp_f32x2(kd_r6), "
			    "kd_fp_f32x2(kd_r4)));" );
			const auto difference = emit( "sub.rn.f32x2 %x, %y, %z;", "sm_100" );
			expect_contains( difference,
			    "kd_r4 = kd_fp_bits2(kd_fp_fsub2_rn(kd_fp_f32x2(kd_r5), "
			    "kd_fp_f32x2(kd_r6)));" );
			expect_contains( difference,
			    "    return make_float2(__fsub_rn(x.x, y.x), __fsub_rn(x.y, y.y));\n" );
			const auto flushed = emit( "fma.rm.ftz.f32x2 %x, %y, %z, %x;", "sm_100" );
			expect_contains(
			    flushed, "kd_r4 = kd_fp_ffma2_rd_ftz(kd_r5, kd_r6, kd_r4);" );
			expect_contains( flushed,
			    "    const std::uint64_t high = "
			    "kd_fp_fmaf_rd_ftz(static_cast<std::uint32_t>(a "
			    ">> 32), static_cast<std::uint32_t>(b >> 32), "
			    "static_cast<std::uint32_t>(c >> "
			    "32));\n" );
			EXPECT_LT( flushed.find( "kd_fp_fmaf_rd_ftz(std::uint32_t" ),
			    flushed.find( "kd_fp_ffma2_rd_ftz(std::uint64_t" ) );
		}

		TEST( FloatArithmeticRender, ReadableKeepsFloatSelectsNativeThroughConsumers )
		{
			const auto output = emit( ".reg .b32 %e, %g, %k;\n"
			                          ".reg .pred %q, %s;\n"
			                          "add.rn.f32 %a, 0f3F800000, 0f00000000;\n"
			                          "add.rn.f32 %b, 0f40000000, 0f00000000;\n"
			                          "setp.lt.f32 %p, %a, %b;\n"
			                          "selp.f32 %c, %a, %b, %p;\n"
			                          "setp.gt.f32 %q, %a, %b;\n"
			                          "selp.f32 %d, %a, %b, %q;\n"
			                          "setp.lt.f32 %s, %c, %d;\n"
			                          "selp.f32 %e, %c, %d, %s;\n"
			                          "div.rn.f32 %g, %e, %a;\n"
			                          "xor.b32 %k, %g, %b;\n",
			    "sm_80", { .readable = true } );
			expect_contains( output, "float c = (a < b ? a : b);" );
			expect_contains( output, "float d = (a > b ? a : b);" );
			expect_contains( output, "(c < d ? c : d)" );
			expect_contains( output, " ^ kd_fp_bits(b)" );
			EXPECT_FALSE( output.contains( "kd_fp_bits(c)" ) ) << output;
		}

		TEST( FloatArithmeticRender, ReadableKeepsExactLiteralSelectArmsNative )
		{
			const auto output = emit( ".reg .b32 %e, %g, %k;\n.reg .pred %q;\n"
			                          "add.rn.f32 %a, 0f3F800000, 0f00000000;\n"
			                          "setp.lt.f32 %p, %a, 0f00000000;\n"
			                          "selp.f32 %b, 0f00000000, %a, %p;\n"
			                          "div.rn.f32 %c, %b, %a;\n"
			                          "mul.rn.f32 %d, %b, %a;\n"
			                          "setp.lt.f32 %q, %a, 0f80000000;\n"
			                          "selp.f32 %e, 0f80000000, %a, %q;\n"
			                          "div.rn.f32 %g, %e, %a;\n"
			                          "mul.rn.f32 %k, %e, %a;\n",
			    "sm_80", { .readable = true } );
			expect_contains( output, "float b = (a < 0.0f ? 0.0f : a);" );
			// A min/max rewrite can change the sign of zero.
			expect_contains( output, "float e = (a < -0.0f ? -0.0f : a);" );
			expect_contains( output, "__fdiv_rn(b, a)" );
			expect_contains( output, "__fmul_rn(e, a)" );
			EXPECT_FALSE( output.contains( "kd_fp_bits(b)" ) ) << output;
			EXPECT_FALSE( output.contains( "kd_fp_bits(e)" ) ) << output;
		}

		TEST( FloatArithmeticRender, ReadableKeepsIntegerSelectArmsBitValued )
		{
			const auto output = emit( ".reg .b32 %e, %g;\n"
			                          "add.rn.f32 %a, 0f3F800000, 0f00000000;\n"
			                          "setp.eq.u32 %p, %a, 3;\n"
			                          "selp.b32 %b, %a, 1, %p;\n"
			                          "selp.b32 %c, %a, 0f00000000, %p;\n"
			                          "add.u32 %d, %b, %c;\n"
			                          "add.u32 %e, %b, %d;\n"
			                          "add.u32 %g, %c, %d;\n",
			    "sm_80", { .readable = true } );
			expect_contains( output, "std::uint32_t b = (" );
			expect_contains( output, "? kd_fp_bits(a) : std::uint32_t{1u})" );
			expect_contains( output, "float c = (" );
			expect_contains( output, "? a : 0.0f)" );
			expect_contains( output, "std::uint32_t d = b + kd_fp_bits(c);" );
		}

		TEST( FloatArithmeticRender, ReadableKeepsInexactLiteralSelectArmsBitValued )
		{
			const auto output = emit( ".reg .b32 %e, %g;\n"
			                          "add.rn.f32 %a, 0f3F800000, 0f00000000;\n"
			                          "setp.eq.u32 %p, %a, 3;\n"
			                          "selp.b32 %b, 0f3F800001, %a, %p;\n"
			                          "selp.b32 %c, 0f3F800001, %a, %p;\n"
			                          "add.u32 %d, %b, %c;\n"
			                          "add.u32 %e, %b, %d;\n"
			                          "add.u32 %g, %c, %d;\n",
			    "sm_80", { .readable = true } );
			expect_contains( output, "? std::uint32_t{1065353217u} : kd_fp_bits(a))" );
		}

		TEST( FloatArithmeticRender, ReadableKeepsLiteralOnlySelectArmsBitValued )
		{
			const auto output = emit( "ld.param.u32 %a, [n];\n"
			                          "setp.eq.u32 %p, %a, 3;\n"
			                          "selp.b32 %b, 0, 0f40000000, %p;\n"
			                          "add.u32 %c, %b, %a;\n"
			                          "add.u32 %d, %c, 1;\n",
			    "sm_80", { .readable = true } );
			// Exact float encodings alone don't establish a floating-point use.
			expect_contains(
			    output, "? std::uint32_t{0u} : std::uint32_t{1073741824u}" );
			EXPECT_FALSE( output.contains( "0.0f" ) ) << output;
			EXPECT_FALSE( output.contains( "2.0f" ) ) << output;
		}

		TEST( FloatArithmeticRender, ReadableKeepsLaterIntegerWritesOutOfSelectStorage )
		{
			const auto output = emit( ".reg .b32 %r;\n.reg .pred %q;\n"
			                          "add.rn.f32 %a, 0f3F800000, 0f00000000;\n"
			                          "setp.lt.f32 %p, %a, 0f00000000;\n"
			                          "selp.f32 %b, %a, 0f00000000, %p;\n"
			                          "shfl.sync.idx.b32 %a|%q, %a, %r, 0x1f, "
			                          "0xffffffff;\n"
			                          "div.rn.f32 %c, %b, %a;\n"
			                          "add.u32 %d, %b, %a;\n",
			    "sm_80", { .readable = true } );
			// The later shuffle forces `a` into bit storage even at the earlier select.
			EXPECT_FALSE( output.contains( "float b" ) ) << output;
			expect_contains( output, "std::uint32_t b = (" );
			expect_contains( output, "? a : std::uint32_t{0u});" );
			expect_contains( output, "kd_fp_f32(b)" );
			expect_contains( output, "std::uint32_t d = b + a;" );
			EXPECT_FALSE( output.contains( "__int2float" ) ) << output;
		}

		TEST( FloatArithmeticRender, ReadableKeepsDoubleSelectsNative )
		{
			const auto output
			    = emit( "add.rn.f64 %x, 0d3FF0000000000000, 0d0000000000000000;\n"
			            "add.rn.f64 %y, 0d4000000000000000, 0d0000000000000000;\n"
			            "setp.lt.f64 %p, %x, %y;\n"
			            "selp.f64 %z, %x, %y, %p;\n"
			            "mul.rn.f64 %x, %z, %z;\n",
			        "sm_80", { .readable = true } );
			expect_contains( output, "double z = (x < y ? x : y);" );
			expect_contains( output, "__dmul_rn(z, z)" );
		}

		TEST( FloatArithmeticRender, RendersFloatingParametersNatively )
		{
			constexpr std::string_view parameters = ".param .f32 scale";
			constexpr std::string_view body = "ld.param.f32 %a, [scale];\n"
			                                  "mul.rn.f32 %b, %a, 0f40000000;\n"
			                                  "add.rn.f32 %c, %b, %a;\n"
			                                  "mul.rn.f32 %d, %c, %b;\n";
			const auto readable
			    = emit_parameters( parameters, body, { .readable = true } );
			expect_contains( readable, "float kd_p0" );
			expect_contains( readable, "float b = __fmul_rn(kd_p0, 2.0f);" );
			expect_contains( readable, "float d = __fmul_rn(__fadd_rn(b, kd_p0), b);" );
			EXPECT_FALSE( readable.contains( "float a" ) ) << readable;
			EXPECT_FALSE( readable.contains( "kd_fp_f32(kd_p0)" ) ) << readable;
			EXPECT_FALSE( readable.contains( "kd_fp_bits(kd_p0)" ) ) << readable;

			const auto flat = emit_parameters( parameters, body );
			expect_contains( flat, "std::uint32_t kd_p0" );
			expect_contains( flat, "kd_r0 = kd_p0;" );
			expect_contains( flat, "kd_fp_f32(kd_r0)" );
			EXPECT_FALSE( flat.contains( "float kd_p0" ) ) << flat;
		}

		TEST( FloatArithmeticRender, KeepsGuardedParameterCopiesInFloatStorage )
		{
			const auto readable
			    = emit_parameters( ".param .u32 count, .param .f32 scale",
			        "ld.param.u32 %c, [count];\n"
			        "setp.ne.u32 %p, %c, 0;\n"
			        "@%p ld.param.f32 %a, [scale];\n"
			        "mul.rn.f32 %b, %a, %a;\n"
			        "add.rn.f32 %d, %b, %a;\n",
			        { .readable = true } );
			expect_contains( readable, "float a{};" );
			expect_contains( readable, ") a = kd_p1;" );
			expect_contains( readable, "__fmul_rn(a, a)" );
			EXPECT_FALSE( readable.contains( "kd_fp_f32(a)" ) ) << readable;
			EXPECT_FALSE( readable.contains( "std::uint32_t a" ) ) << readable;
		}

		TEST( FloatArithmeticRender, KeepsBitWritesAndDoubleParametersExact )
		{
			const auto readable
			    = emit_parameters( ".param .f32 scale, .param .f64 bias",
			        ".reg .b32 %e, %g;\n"
			        "ld.param.f32 %a, [scale];\n"
			        "mul.rn.f32 %b, %a, 0f40000000;\n"
			        "xor.b32 %e, %a, %b;\n"
			        "mov.b32 %a, %b;\n"
			        "mul.rn.f32 %c, %b, %a;\n"
			        "add.rn.f32 %d, %b, %a;\n"
			        "add.u32 %g, %e, %e;\n"
			        "ld.param.f64 %x, [bias];\n"
			        "cvt.f64.f32 %y, %b;\n"
			        "add.rn.f64 %z, %x, %x;\n"
			        "add.rn.f64 %x, %z, %z;\n",
			        { .readable = true } );
			expect_contains( readable, "std::uint32_t a = __float_as_uint(kd_p0);" );
			expect_contains( readable, "float b = __fmul_rn(kd_fp_f32(a), 2.0f);" );
			expect_contains( readable, "std::uint32_t e = a ^ kd_fp_bits(b);" );
			expect_contains( readable, "a = kd_fp_bits(b);" );
			expect_contains( readable, "float c = __fmul_rn(b, kd_fp_f32(a));" );
			expect_contains( readable, "float d = __fadd_rn(b, kd_fp_f32(a));" );
			expect_contains( readable, "std::uint32_t g = e + e;" );
			expect_contains( readable, "double x = kd_p1;" );
			expect_contains( readable, "double y = static_cast<double>(b);" );
			expect_contains( readable, "double z = __dadd_rn(x, x);" );
			EXPECT_FALSE( readable.contains( "kd_fp_f64(kd_p1)" ) ) << readable;
			EXPECT_FALSE( readable.contains( "kd_fp_f32(b)" ) ) << readable;
		}

		TEST( FloatArithmeticRender, ReadsFloatingLoadsNatively )
		{
			constexpr std::string_view parameters = ".param .u64 ptr";
			constexpr std::string_view body = "ld.param.u64 %x, [ptr];\n"
			                                  "ld.global.f32 %a, [%x];\n"
			                                  "ld.global.f32 %b, [%x];\n"
			                                  "mul.rn.f32 %c, %a, %b;\n"
			                                  "add.rn.f32 %d, %a, %c;\n";
			const auto readable
			    = emit_parameters( parameters, body, { .readable = true } );
			expect_contains( readable, "float a = kd_load_global<float>(kd_p0);" );
			expect_contains( readable, "__fmul_rn(a, kd_load_global<float>(kd_p0))" );
			EXPECT_FALSE( readable.contains( "kd_fp_f32(" ) ) << readable;
			EXPECT_FALSE( readable.contains( "std::uint32_t" ) ) << readable;

			const auto volatile_read = emit_parameters( parameters,
			    "ld.param.u64 %x, [ptr];\n"
			    "ld.volatile.global.f32 %a, [%x];\n"
			    "mul.rn.f32 %b, %a, %a;\n"
			    "add.rn.f32 %c, %b, %b;\n",
			    { .readable = true } );
			expect_contains( volatile_read, "std::uint32_t a = " );
			expect_contains( volatile_read, "kd_fp_f32(a)" );
			EXPECT_FALSE( volatile_read.contains( "kd_load_global<float>" ) )
			    << volatile_read;
		}
	}
}
