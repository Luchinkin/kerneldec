#include <kerneldec/cuda/emit.hh>
#include <kerneldec/ptx/lift.hh>
#include <kerneldec/ptx/module.hh>

#include "ptx/instruction_table.hh"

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
		    = ".reg .f32 %f, %g; .reg .f64 %fd; .reg .f16 %h; .reg .b16 %k; .reg .u32 %r; "
		      ".reg .b8 %byte; .reg .b64 %x; .reg .b32 %w;\n";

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
			const auto start = text.rfind( body );
			ASSERT_NE( start, std::string::npos );
			const auto offset = body.find( offending );
			ASSERT_NE( offset, std::string_view::npos );
			EXPECT_EQ( error.span.offset, start + offset );
			EXPECT_EQ( error.span.length, offending.size() );
		}

		void expect_parse_error(
		    std::string_view body, std::string_view offending, std::string_view message )
		{
			const auto text = module_text( body );
			const auto parsed = ptx::parse_module( text );
			ASSERT_FALSE( parsed ) << text;
			expect_span( parsed.error(), text, body, offending, message );
		}

		void expect_lift_error( std::string_view body, std::string_view offending,
		    std::string_view message, std::string_view version = "9.5",
		    std::string_view target = "sm_80" )
		{
			const auto text = module_text( body, version, target );
			const auto parsed = ptx::parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message << "\n" << text;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_FALSE( lifted ) << text;
			expect_span( lifted.error(), text, body, offending, message );
		}

		ir::kernel lift_kernel( std::string_view body, std::string_view target = "sm_80" )
		{
			const auto parsed = ptx::parse_module( module_text( body, "9.5", target ) );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			return std::move( lifted->kernels.front() );
		}

		std::string emit( std::string_view body, std::string_view target = "sm_80",
		    bool readable = false )
		{
			const auto parsed = ptx::parse_module( module_text( body, "9.5", target ) );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			const auto emitted = cuda::emit_cuda( *lifted, { .readable = readable } );
			EXPECT_TRUE( emitted ) << emitted.error().message;
			return *emitted;
		}

		std::string emit_parameters(
		    std::string_view parameters, std::string_view body, bool readable = false )
		{
			const auto text = ".version 9.5\n.target sm_80\n.address_size 64\n"
			                  ".visible .entry kernel("
			    + std::string( parameters ) + ")\n{\n" + std::string( registers )
			    + std::string( body ) + "\n}\n";
			const auto parsed = ptx::parse_module( text );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			const auto emitted = cuda::emit_cuda( *lifted, { .readable = readable } );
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

		ir::width width( const ir::kernel& kernel, ir::expression_id id )
		{
			return kernel.expressions.at( id.index ).type;
		}

		ir::expression_id assigned( const ir::kernel& kernel )
		{
			return std::get<ir::assign>( kernel.statements.back().operation ).value;
		}

		TEST( FloatConvertDecode, KeepsIntegerConversionsAndTheirModifierErrors )
		{
			const auto integer
			    = ptx::parse_module( module_text( "cvt.u32.u16 %r, %k;" ) );
			ASSERT_TRUE( integer ) << integer.error().message;
			EXPECT_TRUE( std::holds_alternative<ptx::convert>(
			    integer->entries[ 0 ].instructions[ 0 ].operation ) );
			const auto floating
			    = ptx::parse_module( module_text( "cvt.rn.f32.u16 %f, %k;" ) );
			ASSERT_TRUE( floating ) << floating.error().message;
			EXPECT_TRUE( std::holds_alternative<ptx::float_convert>(
			    floating->entries[ 0 ].instructions[ 0 ].operation ) );
			expect_parse_error(
			    "cvt.rn.u32.u16 %r, %k;", ".rn", "unsupported modifier '.rn'" );
			expect_parse_error(
			    "cvt.sat.u8.u32 %r, %r;", ".sat", "unsupported modifier '.sat'" );
			expect_parse_error(
			    "cvt.ftz.sat.s32.u32 %r, %r;", ".ftz", "unsupported modifier '.ftz'" );
		}

		TEST( FloatConvertDecode, AcceptsSuffixQualifiersWithoutChangingTheirSemantics )
		{
			EXPECT_EQ( emit( "cvt.f32.f64.rn.ftz.sat %f, %fd;" ),
			    emit( "cvt.rn.ftz.sat.f32.f64 %f, %fd;" ) );
			EXPECT_EQ( emit( "cvt.bf16.f16.rz %k, %h;", "sm_90" ),
			    emit( "cvt.rz.bf16.f16 %k, %h;", "sm_90" ) );
			EXPECT_EQ( emit( "cvt.rn.bf16.f32.pzo %k, %f;", "sm_107f" ),
			    emit( "cvt.rn.pzo.bf16.f32 %k, %f;", "sm_107f" ) );
			EXPECT_EQ( emit( "cvt.bf16x2.e5m2x2.rn.relu.scaled::n2::ue8m0.satfinite "
			                 "%w, %k, %k;",
			               "sm_120f" ),
			    emit( "cvt.rn.relu.satfinite.scaled::n2::ue8m0.bf16x2.e5m2x2 "
			          "%w, %k, %k;",
			        "sm_120f" ) );
			expect_lift_error( "cvt.f32.f64.sat %f, %fd;", "cvt.f32.f64.sat",
			    "'cvt.f32.f64' requires a floating-point rounding modifier" );
			expect_lift_error( "cvt.f64.f32.rn %fd, %f;", ".rn",
			    "'cvt.f64.f32' does not allow rounding modifier '.rn'" );
			expect_parse_error(
			    "cvt.rn.f32.f64.rz %f, %fd;", ".rz", "unsupported modifier '.rz'" );
			expect_parse_error( "cvt.rn.scaled::n1::ue8m0.e4m3x2.f32.scaled::n2::ue8m0 "
			                    "%k, %f, %g, %k;",
			    ".scaled::n2::ue8m0", "unsupported modifier '.scaled::n2::ue8m0'" );
			expect_parse_error(
			    "cvt.u32.u16.rn %r, %k;", ".rn", "unsupported modifier '.rn'" );
		}

		TEST( FloatConvertDecode, RejectsUnsupportedModifiersAndTypesAtTheirSpans )
		{
			expect_parse_error(
			    "cvt.relu.s32.u32 %r, %r;", ".relu", "unsupported modifier '.relu'" );
			expect_parse_error(
			    "cvt.rn.rz.f32.f64 %f, %fd;", ".rz", "unsupported modifier '.rz'" );
			expect_parse_error(
			    "cvt.sat.ftz.f32.f64 %f, %fd;", ".ftz", "unsupported modifier '.ftz'" );
			expect_parse_error( "cvt.rs.satfinite.e4m3x4.f32 %r, %f, %g, %f, %g;", "%f",
			    "expected '{'" );
			expect_parse_error(
			    "cvt.rn.satfinite.scaled::n1::ue8m0.e4m3x2.f32 %k, %f, %g;", ";",
			    "expected ','" );
			expect_parse_error( "cvt.rn.scaled::n2::ue8m0.f32.f64 %f, %fd;",
			    ".scaled::n2::ue8m0", "unsupported modifier '.scaled::n2::ue8m0'" );
			expect_parse_error( "cvt.rn.satfinite.e2m1x2.f64 %byte, %fd;", ".f64",
			    "unsupported type '.f64'" );
		}

		TEST( FloatConvertLift, RequiresTheIsaRoundingModifiers )
		{
			expect_lift_error( "cvt.f32.s32 %f, %r;", "cvt.f32.s32",
			    "'cvt.f32.s32' requires a floating-point rounding modifier" );
			expect_lift_error( "cvt.ftz.sat.f32.f64 %f, %fd;", "cvt.ftz.sat.f32.f64",
			    "'cvt.f32.f64' requires a floating-point rounding modifier" );
			expect_lift_error( "cvt.s32.f32 %r, %f;", "cvt.s32.f32",
			    "'cvt.s32.f32' requires an integer rounding modifier" );
			expect_lift_error( "cvt.rn.f64.f32 %fd, %f;", ".rn",
			    "'cvt.f64.f32' does not allow rounding modifier '.rn'" );
			expect_lift_error( "cvt.rn.f32.f32 %f, %g;", ".rn",
			    "'cvt.f32.f32' does not allow rounding modifier '.rn'" );
			expect_lift_error( "cvt.rni.f32.s32 %f, %r;", ".rni",
			    "'cvt.f32.s32' does not allow rounding modifier '.rni'" );
			expect_lift_error( "cvt.rpi.f32.f64 %f, %fd;", ".rpi",
			    "'cvt.f32.f64' does not allow rounding modifier '.rpi'" );
			expect_lift_error( "cvt.rz.u32.f32 %r, %f;", ".rz",
			    "'cvt.u32.f32' does not allow rounding modifier '.rz'" );
		}

		TEST( FloatConvertLift, RestrictsFlushToSinglePrecisionAndExactHardwareBehavior )
		{
			expect_lift_error( "cvt.ftz.f64.f16 %fd, %h;", ".ftz",
			    "'cvt.f64.f16' does not allow modifier '.ftz'" );
			expect_lift_error( "cvt.rni.ftz.s32.f64 %r, %fd;", ".ftz",
			    "'cvt.s32.f64' does not allow modifier '.ftz'" );
		}

		TEST( FloatConvertRender, KeepsDirectedFlushOnTheHalfConversion )
		{
			const auto output = emit( "cvt.rm.ftz.f16.f32 %x, %f;\n"
			                          "cvt.rp.ftz.sat.f16.f32 %k, 0f00000001;" );
			expect_contains(
			    output, "asm(\"cvt.rm.ftz.f16.f32 %0, %1;\" : \"=l\"(kd_r7)" );
			expect_contains(
			    output, "asm(\"cvt.rp.ftz.sat.f16.f32 %0, %1;\" : \"=h\"(kd_r4)" );
			EXPECT_EQ( output.find( "kd_cvt_ftz" ), std::string::npos );
		}

		TEST( FloatConvertLift, EnforcesTypesTargetsAndOperands )
		{
			expect_lift_error( "cvt.rn.f32.b32 %f, %r;", "cvt.rn.f32.b32",
			    "'cvt.f32.b32' does not support type .b32" );
			expect_lift_error( "cvt.f64.f32 %fd, %f;", "cvt.f64.f32",
			    "'cvt.f64.f32' requires sm_13 or newer", "2.3", "sm_12" );
			expect_lift_error( "cvt.rn.f32.s32 %r, %r;", "%r",
			    "expected a 32-bit floating-point register or a bit-size register of "
			    "at "
			    "least 32 bits" );
			expect_lift_error( "cvt.f32.f16 %f, 0f3F800000;", "0f3F800000",
			    "literal operands of type .f16 are unsupported" );
			expect_lift_error( "cvt.rn.f32.s32 %f, 0f3F800000;", "0f3F800000",
			    "floating-point literals require a floating-point or bit-size "
			    "instruction type" );
		}

		TEST( FloatConvertLift, LowersFlushRoundingAndSaturationInOrder )
		{
			const auto kernel = lift_kernel( "cvt.rn.ftz.sat.f32.f64 %f, %fd;" );
			const auto value = assigned( kernel );
			EXPECT_EQ( width( kernel, value ), ir::width::b32 );
			const auto& converted = node<ir::float_convert>(
			    kernel, node<ir::float_clamp_unit>( kernel, value ).value );
			EXPECT_EQ( converted.rounding, ir::conversion_rounding::nearest_even );
			EXPECT_TRUE( converted.flush_tiny );
			EXPECT_EQ( width( kernel, converted.value ), ir::width::b64 );

			const auto integer = lift_kernel( "cvt.rzi.ftz.s32.f32 %r, %f;" );
			const auto& rounded
			    = node<ir::float_to_integer>( integer, assigned( integer ) );
			EXPECT_EQ( rounded.rounding, ir::conversion_rounding::toward_zero );
			EXPECT_TRUE( rounded.signed_result );
			node<ir::float_flush_subnormal>( integer, rounded.value );

			const auto widened = lift_kernel( "cvt.ftz.f32.f16 %f, %h;" );
			const auto& exact = node<ir::float_convert>( widened, assigned( widened ) );
			EXPECT_FALSE( exact.flush_tiny );
			node<ir::variable_read>( widened, exact.value );
		}

		TEST( FloatConvertLift, ExtendsNarrowIntegersAndRelaxedDestinations )
		{
			const auto kernel = lift_kernel( "cvt.rm.f16.s8 %h, %byte;" );
			const auto value = assigned( kernel );
			EXPECT_EQ( width( kernel, value ), ir::width::b16 );
			const auto& converted = node<ir::integer_to_float>( kernel, value );
			EXPECT_EQ( converted.rounding, ir::conversion_rounding::toward_negative );
			EXPECT_TRUE( converted.signed_source );
			EXPECT_EQ( width( kernel, converted.value ), ir::width::b32 );
			node<ir::sign_extend>( kernel, converted.value );

			const auto relaxed = lift_kernel( "cvt.rni.s16.f32 %x, %f;" );
			const auto& extended
			    = node<ir::sign_extend>( relaxed, assigned( relaxed ) );
			EXPECT_EQ( width( relaxed, extended.value ), ir::width::b16 );
			node<ir::float_to_integer>( relaxed, extended.value );
		}

		TEST( FloatConvertLift, KeepsSameFormatConversionsExplicit )
		{
			const auto single = lift_kernel( "cvt.f32.f32 %f, %g;" );
			node<ir::variable_read>( single, assigned( single ) );
			const auto half = lift_kernel( "cvt.f16.f16 %h, %k;" );
			node<ir::float_canonicalize_nan>( half, assigned( half ) );
			const auto clamped = lift_kernel( "cvt.sat.f16.f16 %h, %k;" );
			const auto& unit
			    = node<ir::float_clamp_unit>( clamped, assigned( clamped ) );
			node<ir::variable_read>( clamped, unit.value );
			const auto integral = lift_kernel( "cvt.rpi.f64.f64 %fd, %fd;" );
			EXPECT_EQ( node<ir::float_round_integral>( integral, assigned( integral ) )
			               .rounding,
			    ir::conversion_rounding::toward_positive );
			const auto flushed = lift_kernel( "cvt.ftz.f32.f32 %f, %g;" );
			node<ir::float_flush_subnormal>( flushed, assigned( flushed ) );
		}

		TEST( FloatConvertRender, UsesCudaConversionIntrinsics )
		{
			expect_contains( emit( "cvt.rn.f32.s32 %f, %r;" ),
			    "kd_r0 = __float_as_uint(__int2float_rn(kd_cvt_s32(kd_r5)));" );
			expect_contains( emit( "cvt.rz.f64.u32 %fd, %r;" ),
			    "kd_r2 = "
			    "static_cast<std::uint64_t>(__double_as_longlong(__uint2double_rn(kd_"
			    "r5)));" );
			expect_contains( emit( "cvt.rni.s64.f32 %x, %f;" ),
			    "kd_r7 = "
			    "static_cast<std::uint64_t>(__float2ll_rn(__uint_as_float(kd_r0)));" );
			expect_contains( emit( "cvt.rm.f32.f64 %f, %fd;" ),
			    "kd_r0 = __float_as_uint(__double2float_rd(kd_cvt_f64(kd_r2)));" );
			expect_contains( emit( "cvt.f64.f32 %fd, %f;" ),
			    "kd_r2 = "
			    "static_cast<std::uint64_t>(__double_as_longlong(static_cast<double>(__"
			    "uint_as_float(kd_r0))));" );
			expect_contains( emit( "cvt.rmi.f32.f32 %f, %g;" ),
			    "kd_r0 = __float_as_uint(floorf(__uint_as_float(kd_r1)));" );
			const auto half = emit( "cvt.rp.f16.f32 %h, %f;" );
			expect_contains( half, "\n#include <cuda_fp16.h>\n" );
			expect_contains( half,
			    "kd_r3 = __half_as_ushort(__float2half_ru(__uint_as_float(kd_r0)));" );
			expect_contains( emit( "cvt.rzi.f16.f16 %h, %k;" ),
			    "kd_r3 = __half_as_ushort(htrunc(__ushort_as_half(kd_r4)));" );
		}

		TEST( FloatConvertRender, ReadsFoldedArithmeticWithoutRoundTripsThroughBits )
		{
			const auto output = emit( "add.rn.f32 %f, %g, 0f3f000000;\n"
			                          "cvt.rzi.s32.f32 %r, %f;\n"
			                          "mul.rn.f64 %fd, %x, 0d4000000000000000;\n"
			                          "cvt.rpi.u32.f64 %w, %fd;",
			    "sm_80", true );
			expect_contains( output, "__float2int_rz(__fadd_rn(" );
			expect_contains( output, "__double2uint_ru(__dmul_rn(" );
		}

		TEST( FloatConvertRender, PreservesRoundingAcrossNativeConversionResults )
		{
			const auto output = emit( "cvt.rn.f32.s32 %f, %r;\n"
			                          "cvt.f64.f32 %fd, %f;\n"
			                          "cvt.rpi.f64.f64 %x, %fd;\n"
			                          "cvt.rmi.s32.f64 %w, %x;",
			    "sm_80", true );
			expect_contains( output,
			    "__double2int_rd(ceil(static_cast<double>(__int2float_rn(kd_cvt_s32(" );
		}

		TEST( FloatConvertRender, FlushesRawSubnormalBeforeRoundingUp )
		{
			const auto output
			    = emit( "cvt.rpi.ftz.s32.f32 %r, 0f00000001;", "sm_80", true );
			expect_contains( output, "__float2int_ru(__uint_as_float(kd_cvt_ftz(" );
		}

		TEST( FloatConvertRender, UsesExactHelpersWhereNoIntrinsicMatches )
		{
			const auto flushed = emit( "cvt.rn.ftz.sat.f32.f64 %f, %fd;" );
			expect_contains(
			    flushed, "kd_r0 = kd_cvt_sat32(kd_cvt_f32_f64_rn_ftz(kd_r2));" );
			expect_contains( flushed,
			    "fabsf(__double2float_rn(__dmul_rn(value, 18446744073709551616.0))) < "
			    "0x1p-62f" );
			const auto directed = emit( "cvt.rz.f16.f64 %h, %fd;" );
			expect_contains( directed, "kd_r3 = kd_cvt_f16_f64_rz(kd_r2);" );
			expect_contains( directed,
			    "return __half_as_ushort(__float2half_rz(__uint_as_float(odd)));" );
			const auto narrow = emit( "cvt.rmi.u8.f64 %byte, %fd;" );
			expect_contains( narrow, "kd_r6 = kd_cvt_u8_f64_rd(kd_cvt_f64(kd_r2));" );
			expect_contains( narrow, "return static_cast<std::uint8_t>(128u);" );
			expect_contains(
			    emit( "cvt.ftz.f32.f32 %f, %g;" ), "kd_r0 = kd_cvt_ftz(kd_r1);" );
			expect_contains(
			    emit( "cvt.f64.f16 %fd, %h;" ), "kd_r2 = kd_cvt_f64_f16(kd_r3);" );
			expect_contains(
			    emit( "cvt.f16.f16 %h, %k;" ), "kd_r3 = kd_cvt_canonical16(kd_r4);" );
		}

		TEST( NarrowConvertDecode, SelectsNarrowFormatsAndOperandCounts )
		{
			const auto parsed = ptx::parse_module( module_text(
			    "cvt.rn.satfinite.relu.e4m3x2.f32 %k, %f, %g; cvt.rna.tf32.f32 %r, %f; "
			    "cvt.rn.relu.satfinite.bf16x2.e2m1x2 %r, %byte;" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& instructions = parsed->entries[ 0 ].instructions;
			const auto& pack
			    = std::get<ptx::narrow_convert>( instructions[ 0 ].operation );
			EXPECT_EQ( pack.destination_format, ptx::narrow_format::e4m3x2 );
			EXPECT_EQ( pack.source_format, ptx::narrow_format::f32 );
			EXPECT_TRUE( pack.low_source && pack.relu && pack.saturate_finite );
			const auto& tf32
			    = std::get<ptx::narrow_convert>( instructions[ 1 ].operation );
			EXPECT_EQ( tf32.rounding->mode, ptx::convert_rounding::nearest_away );
			EXPECT_FALSE( tf32.low_source );
			const auto& unpack
			    = std::get<ptx::narrow_convert>( instructions[ 2 ].operation );
			EXPECT_EQ( unpack.destination_format, ptx::narrow_format::bf16x2 );
			EXPECT_EQ( unpack.source_format, ptx::narrow_format::e2m1x2 );
			EXPECT_FALSE( unpack.low_source );
		}

		TEST( NarrowConvertDecode, ReadsRandomBitsLanesAndScaleFactors )
		{
			const auto parsed = ptx::parse_module( module_text(
			    "cvt.rs.satfinite.relu.e2m1x4.f32 %k, {%f, %g, %f, %g}, %w; "
			    "cvt.rn.satfinite.pzo.scaled::n1::ue8m0.e4m3x2.f32 %k, %f, "
			    "%g, %byte; cvt.rs.relu.f16x2.f32 %w, %f, %g, %w; "
			    "cvt.rn.pzo.bf16.f32 %k, %f;" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& instructions = parsed->entries[ 0 ].instructions;
			const auto& quad
			    = std::get<ptx::narrow_convert>( instructions[ 0 ].operation );
			EXPECT_EQ( quad.destination_format, ptx::narrow_format::e2m1x4 );
			EXPECT_EQ( quad.rounding->mode, ptx::convert_rounding::stochastic );
			ASSERT_TRUE( quad.lanes );
			EXPECT_EQ( quad.lanes->elements.size(), 4u );
			EXPECT_TRUE( quad.random_bits && !quad.scale && !quad.low_source );
			const auto& scaled
			    = std::get<ptx::narrow_convert>( instructions[ 1 ].operation );
			ASSERT_TRUE( scaled.scale );
			EXPECT_EQ( scaled.scale->kind, ptx::convert_scale::single );
			EXPECT_TRUE(
			    scaled.positive_zero && scaled.low_source && !scaled.random_bits );
			const auto& pair
			    = std::get<ptx::float_convert>( instructions[ 2 ].operation );
			EXPECT_TRUE( pair.low_source && pair.random_bits && pair.relu );
			const auto& single
			    = std::get<ptx::float_convert>( instructions[ 3 ].operation );
			EXPECT_TRUE( single.positive_zero && !single.random_bits );
		}

		TEST( NarrowConvertLift, EnforcesVersionsTargetsAndFamilies )
		{
			expect_lift_error( "cvt.rn.tf32.f32 %r, %f;", "cvt.rn.tf32.f32",
			    "'cvt.tf32.f32' requires sm_90 or newer" );
			expect_lift_error( "cvt.rn.satfinite.tf32.f32 %r, %f;",
			    "cvt.rn.satfinite.tf32.f32",
			    "'cvt.satfinite.tf32.f32' requires sm_100 or newer", "9.5", "sm_90" );
			expect_lift_error( "cvt.rn.satfinite.e4m3x2.f32 %k, %f, %g;",
			    "cvt.rn.satfinite.e4m3x2.f32",
			    "'cvt.e4m3x2.f32' requires PTX 8.1 or newer on sm_89", "7.8", "sm_89" );
			lift_kernel( "cvt.rn.satfinite.e4m3x2.f32 %k, %f, %g;", "sm_89" );
			expect_lift_error( "cvt.rn.satfinite.e2m1x2.f32 %byte, %f, %g;",
			    "cvt.rn.satfinite.e2m1x2.f32",
			    "'cvt.e2m1x2.f32' requires target sm_100f, sm_101f or sm_120f", "9.5",
			    "sm_120" );
			expect_lift_error( "cvt.rn.satfinite.e4m3x2.bf16x2 %k, %r;",
			    "cvt.rn.satfinite.e4m3x2.bf16x2",
			    "'cvt.e4m3x2.bf16x2' requires target sm_100f, sm_110f or sm_120f",
			    "9.5", "sm_110" );
			expect_lift_error( "cvt.rn.f16x2.e2m3x2 %r, %k;", "cvt.rn.f16x2.e2m3x2",
			    "'cvt.f16x2.e2m3x2' requires target sm_100f, sm_101f or sm_120f", "9.5",
			    "sm_103" );
			for ( const auto target :
			    { "sm_100a", "sm_103f", "sm_110a", "sm_120a", "sm_120f", "sm_121a" } )
			{
				SCOPED_TRACE( target );
				lift_kernel( "cvt.rn.satfinite.e2m1x2.f32 %byte, %f, %g;", target );
				lift_kernel( "cvt.rn.satfinite.e4m3x2.bf16x2 %k, %w;", target );
			}
		}

		TEST( NarrowConvertLift, EnforcesArchitectureSpecificFormatsAndModifiers )
		{
			expect_lift_error( "cvt.rs.f16x2.f32 %w, %f, %g, %w;", "cvt.rs.f16x2.f32",
			    "'cvt.rs.f16x2.f32' requires target sm_100a, sm_103a or sm_107a", "9.5",
			    "sm_120a" );
			expect_lift_error( "cvt.rs.satfinite.e4m3x4.f32 %w, {%f, %g, %f, %g}, %w;",
			    "cvt.rs.satfinite.e4m3x4.f32",
			    "'cvt.e4m3x4.f32' requires target sm_100a, sm_103a or sm_107a", "9.5",
			    "sm_120a" );
			expect_lift_error( "cvt.rs.f16x2.f32 %w, %f, %g, %w;", "cvt.rs.f16x2.f32",
			    "'cvt.rs.f16x2.f32' requires PTX 8.7 or newer", "8.6", "sm_100a" );
			expect_lift_error( "cvt.rz.satfinite.e4m3x2.f32 %k, %f, %g;",
			    "cvt.rz.satfinite.e4m3x2.f32", "'cvt.rz' requires target sm_107f",
			    "9.5", "sm_120f" );
			expect_lift_error( "cvt.rn.pzo.f16.f32 %k, %f;", "cvt.rn.pzo.f16.f32",
			    "'cvt.pzo.f16.f32' requires target sm_107f", "9.5", "sm_120f" );
			expect_lift_error( "cvt.rn.satfinite.s2f6x2.f32 %k, %f, %g;",
			    "cvt.rn.satfinite.s2f6x2.f32",
			    "'cvt.s2f6x2.f32' requires PTX 9.1 or newer", "9.0", "sm_120a" );
			expect_lift_error( "cvt.rz.satfinite.s2f6x2.f32 %k, %f, %g;",
			    "cvt.rz.satfinite.s2f6x2.f32",
			    "'cvt.rz.s2f6x2' requires target sm_107a", "9.5", "sm_120a" );
			expect_lift_error( "cvt.rn.satfinite.s2f6x2.f32 %k, %f, %g;",
			    "cvt.rn.satfinite.s2f6x2.f32",
			    "'cvt.s2f6x2.f32' requires target sm_100a, sm_103a, sm_107a, sm_110a, "
			    "sm_120a or sm_121a",
			    "9.5", "sm_120f" );
			for ( const auto& [ body, target ] :
			    { std::pair{
			          "cvt.rs.satfinite.relu.bf16x2.f32 %w, %f, %g, %w;", "sm_103a" },
			        std::pair{
			            "cvt.rz.satfinite.relu.pzo.scaled::n1::ue8m0.e2m1x2.bf16x2 "
			            "%byte, %w, %byte;",
			            "sm_107f" },
			        std::pair{
			            "cvt.rz.satfinite.scaled::n2::ue8m0.s2f6x2.bf16x2 %k, %w, %k;",
			            "sm_107a" },
			        std::pair{
			            "cvt.rn.satfinite.relu.scaled::n2::ue8m0.bf16x2.e2m1x2 %w, "
			            "%byte, %k;",
			            "sm_120f" },
			        std::pair{
			            "cvt.rn.satfinite.scaled::n2::ue8m0.bf16x2.ue5m3x2 %w, %k, %k;",
			            "sm_107f" } } )
			{
				SCOPED_TRACE( body );
				lift_kernel( body, target );
			}
		}

		TEST( NarrowConvertLift, MarksDocDerivedRules )
		{
			const auto doc_derived = []( std::string_view name )
			{
				for ( const auto family : ptx::instruction_rules() )
				{
					for ( const auto& rule : family )
					{
						if ( rule.mnemonic == name )
						{
							return rule.doc_derived;
						}
					}
				}
				ADD_FAILURE() << name;
				return false;
			};
			for ( const auto name :
			    { "cvt.rs", "cvt.rz", "cvt.pzo", "cvt.scaled::n1::ue8m0",
			        "cvt.rz.s2f6x2", "cvt.e2m1x4.f32", "cvt.ue5m3x2.bf16x2" } )
			{
				EXPECT_TRUE( doc_derived( name ) ) << name;
			}
			for ( const auto name :
			    { "cvt.s2f6x2.f32", "cvt.bf16x2.s2f6x2", "cvt.bf16x2.e2m1x2" } )
			{
				EXPECT_FALSE( doc_derived( name ) ) << name;
			}
		}

		TEST( NarrowConvertLift, RequiresIsaModifiersAndExactRegisters )
		{
			expect_lift_error( "cvt.rn.e4m3x2.f32 %k, %f, %g;", "cvt.rn.e4m3x2.f32",
			    "'cvt.e4m3x2.f32' requires modifier '.satfinite'", "9.5", "sm_89" );
			expect_lift_error( "cvt.rz.satfinite.e4m3x2.f32 %k, %f, %g;",
			    "cvt.rz.satfinite.e4m3x2.f32", "'cvt.rz' requires sm_107 or newer",
			    "9.5", "sm_89" );
			expect_lift_error( "cvt.satfinite.e4m3x2.f16x2 %k, %r;",
			    "cvt.satfinite.e4m3x2.f16x2",
			    "'cvt.e4m3x2.f16x2' requires rounding modifier '.rn' or '.rz'", "9.5",
			    "sm_89" );
			expect_lift_error( "cvt.rna.relu.tf32.f32 %r, %f;", ".relu",
			    "'cvt.tf32.f32' does not allow modifier '.relu'" );
			expect_lift_error( "cvt.rm.tf32.f32 %r, %f;", ".rm",
			    "'cvt.tf32.f32' does not allow rounding modifier '.rm'", "9.5",
			    "sm_90" );
			expect_lift_error( "cvt.rn.satfinite.f16x2.e4m3x2 %r, %k;", ".satfinite",
			    "'cvt.f16x2.e4m3x2' does not allow modifier '.satfinite'", "9.5",
			    "sm_89" );
			expect_lift_error( "cvt.rn.satfinite.ue8m0x2.f32 %k, %f, %g;", ".rn",
			    "'cvt.ue8m0x2.f32' does not allow rounding modifier '.rn'", "9.5",
			    "sm_120a" );
			expect_lift_error( "cvt.rz.relu.ue8m0x2.bf16x2 %k, %r;", ".relu",
			    "'cvt.ue8m0x2.bf16x2' does not allow modifier '.relu'", "9.5",
			    "sm_120a" );
			expect_lift_error( "cvt.rn.ftz.satfinite.e4m3x2.f32 %k, %f, %g;", ".ftz",
			    "'cvt.e4m3x2.f32' does not allow modifier '.ftz'", "9.5", "sm_89" );
			expect_lift_error( "cvt.rna.f16.f32 %h, %f;", ".rna",
			    "'cvt.f16.f32' does not allow rounding modifier '.rna'" );
			expect_lift_error( "cvt.rn.f32.e4m3x2 %f, %k;", "cvt.rn.f32.e4m3x2",
			    "'cvt.f32.e4m3x2' is not a supported conversion", "9.5", "sm_89" );
			expect_lift_error( "cvt.rn.f16x2.e4m3x2 %w, 0x3c3c;", "0x3c3c",
			    "expected a 16-bit register", "9.5", "sm_89" );
			expect_lift_error( "cvt.rn.satfinite.e4m3x2.f32 %r, %f, %g;", "%r",
			    "expected a 16-bit register", "9.5", "sm_89" );
			expect_lift_error(
			    "cvt.rna.tf32.f32 %x, %f;", "%x", "expected a 32-bit register" );
			expect_lift_error(
			    "cvt.rp.scaled::n1::ue8m0.ue5m3x2.f32 %k, %f, %g, %byte;", ".rp",
			    "'cvt.ue5m3x2.f32' does not allow rounding modifier '.rp'", "9.5",
			    "sm_107f" );
			expect_lift_error( "cvt.rn.relu.ue5m3x2.f32 %k, %f, %g;", ".relu",
			    "'cvt.ue5m3x2.f32' does not allow modifier '.relu'", "9.5", "sm_107f" );
			expect_lift_error(
			    "cvt.rn.satfinite.scaled::n2::ue8m0.e4m3x2.f32 %k, %f, %g, %k;",
			    ".scaled::n2::ue8m0",
			    "'cvt.e4m3x2.f32' does not allow modifier '.scaled::n2::ue8m0'", "9.5",
			    "sm_107f" );
			expect_lift_error( "cvt.rn.satfinite.e4m3x4.f32 %w, {%f, %g, %f, %g};",
			    ".rn", "'cvt.e4m3x4.f32' does not allow rounding modifier '.rn'", "9.5",
			    "sm_100a" );
			expect_lift_error( "cvt.rs.e4m3x4.f32 %w, {%f, %g, %f, %g}, %w;",
			    "cvt.rs.e4m3x4.f32", "'cvt.e4m3x4.f32' requires modifier '.satfinite'",
			    "9.5", "sm_100a" );
			expect_lift_error( "cvt.rs.satfinite.e4m3x4.f32 %w, {%f, %g, %f, %g}, 0x1;",
			    "0x1", "expected a 32-bit register", "9.5", "sm_100a" );
			expect_lift_error( "cvt.rn.satfinite.s2f6x2.f16x2 %k, %w;",
			    "cvt.rn.satfinite.s2f6x2.f16x2",
			    "'cvt.s2f6x2.f16x2' is not a supported conversion", "9.5", "sm_120a" );
			expect_lift_error( "cvt.rn.pzo.f32.f64 %f, %fd;", ".pzo",
			    "'cvt.f32.f64' does not allow modifier '.pzo'" );
			expect_lift_error( "cvt.rs.f16.f32 %h, %f;", ".rs",
			    "'cvt.f16.f32' does not allow rounding modifier '.rs'" );
		}

		TEST( NarrowConvertLift, LowersPacksUnpacksAndTf32 )
		{
			const auto pack = lift_kernel(
			    "cvt.rn.satfinite.relu.e2m1x2.f32 %byte, %f, %g;", "sm_120a" );
			const auto packed = assigned( pack );
			EXPECT_EQ( width( pack, packed ), ir::width::b8 );
			const auto& narrow = node<ir::narrow_pack>( pack, packed );
			EXPECT_EQ( narrow.format, ir::narrow_format::e2m1 );
			EXPECT_EQ( narrow.source, ir::narrow_source::binary32 );
			EXPECT_TRUE( narrow.relu && narrow.saturate_finite );
			EXPECT_NE( narrow.high.index, narrow.low.index );

			const auto exponent
			    = lift_kernel( "cvt.rp.ue8m0x2.bf16x2 %k, %w;", "sm_120a" );
			const auto& scale = node<ir::narrow_pack>( exponent, assigned( exponent ) );
			EXPECT_EQ( scale.source, ir::narrow_source::bfloat16x2 );
			EXPECT_EQ( scale.rounding, ir::conversion_rounding::toward_positive );
			EXPECT_FALSE( scale.saturate_finite );

			const auto unpack = lift_kernel(
			    "cvt.rn.satfinite.relu.bf16x2.e5m2x2 %w, %k;", "sm_120f" );
			const auto& relu = node<ir::float_relu>( unpack, assigned( unpack ) );
			const auto& finite = node<ir::float_saturate_finite>( unpack, relu.value );
			const auto& widened = node<ir::narrow_unpack>( unpack, finite.value );
			EXPECT_EQ( widened.format, ir::narrow_format::e5m2 );
			EXPECT_EQ( widened.result_format, ir::half_format::bfloat16 );
			EXPECT_EQ( width( unpack, finite.value ), ir::width::b32 );

			const auto tf32
			    = lift_kernel( "cvt.rz.satfinite.relu.tf32.f32 %r, %f;", "sm_100" );
			const auto& rounded = node<ir::tf32_convert>( tf32, assigned( tf32 ) );
			EXPECT_EQ( rounded.rounding, ir::tf32_rounding::toward_zero );
			EXPECT_TRUE( rounded.saturate_finite && rounded.relu );
		}

		TEST( NarrowConvertLift, LowersSpellingsWithoutIntrinsicsToInstructions )
		{
			const auto fixed = lift_kernel(
			    "cvt.rn.satfinite.relu.scaled::n2::ue8m0.s2f6x2.f32 %k, %f, %g, %k;",
			    "sm_120a" );
			const auto& scaled = std::get<ir::convert_instruction>(
			    fixed.statements.back().operation );
			EXPECT_EQ( scaled.destination_format, ir::instruction_format::s2f6x2 );
			EXPECT_EQ( scaled.source_format, ir::instruction_format::f32 );
			EXPECT_EQ( scaled.scale, ir::conversion_scale::pair );
			EXPECT_TRUE(
			    scaled.saturate_finite && scaled.relu && !scaled.positive_zero );
			ASSERT_EQ( scaled.sources.size(), 3u );
			EXPECT_EQ( width( fixed, scaled.sources[ 0 ] ), ir::width::b32 );
			EXPECT_EQ( width( fixed, scaled.sources[ 2 ] ), ir::width::b16 );

			const auto quad = lift_kernel(
			    "cvt.rs.satfinite.e2m1x4.f32 %k, {%f, %g, %f, %g}, %w;", "sm_100a" );
			const auto& stochastic
			    = std::get<ir::convert_instruction>( quad.statements.back().operation );
			EXPECT_EQ( stochastic.rounding, ir::instruction_rounding::stochastic );
			EXPECT_EQ( stochastic.sources.size(), 5u );

			const auto fp8
			    = lift_kernel( "cvt.rz.satfinite.e5m2x2.f32 %k, %f, %g;", "sm_107f" );
			EXPECT_TRUE( std::holds_alternative<ir::convert_instruction>(
			    fp8.statements.back().operation ) );

			const auto fp6
			    = lift_kernel( "cvt.rz.satfinite.e2m3x2.f32 %k, %f, %g;", "sm_107f" );
			const auto& truncated = node<ir::narrow_pack>( fp6, assigned( fp6 ) );
			EXPECT_EQ( truncated.rounding, ir::conversion_rounding::toward_zero );

			const auto unsigned_pack
			    = lift_kernel( "cvt.rp.satfinite.ue5m3x2.bf16x2 %k, %w;", "sm_107f" );
			const auto& rounded
			    = node<ir::narrow_pack>( unsigned_pack, assigned( unsigned_pack ) );
			EXPECT_EQ( rounded.format, ir::narrow_format::ue5m3 );
			EXPECT_EQ( rounded.rounding, ir::conversion_rounding::toward_positive );
			EXPECT_TRUE( rounded.saturate_finite );
		}

		TEST( NarrowConvertRender, UsesCudaNarrowFormatIntrinsics )
		{
			const auto tf32 = emit( "cvt.rna.tf32.f32 %r, %f;" );
			expect_contains( tf32, "\n#include <mma.h>\n" );
			expect_contains( tf32,
			    "kd_r5 = "
			    "__float_as_uint(nvcuda::wmma::__float_to_tf32(__uint_as_float(kd_r0)))"
			    ";" );
			const auto fp8 = emit( "cvt.rn.satfinite.e4m3x2.f32 %k, %f, %g;", "sm_89" );
			expect_contains( fp8, "\n#include <cuda_fp8.h>\n" );
			expect_contains( fp8,
			    "kd_r4 = __nv_cvt_float2_to_fp8x2(make_float2(__uint_as_float(kd_r1), "
			    "__uint_as_float(kd_r0)), __NV_SATFINITE, __NV_E4M3);" );
			const auto half
			    = emit( "cvt.rn.satfinite.relu.e5m2x2.f16x2 %k, %w;", "sm_89" );
			expect_contains( half,
			    "kd_r4 = "
			    "kd_cvt_relu_e5m2x2(__nv_cvt_halfraw2_to_fp8x2(kd_half2_raw(kd_r8), "
			    "__NV_SATFINITE, __NV_E5M2));" );
			expect_contains( half,
			    "return static_cast<std::uint16_t>(x & ~(((x & 0x8080u) >> 7) * "
			    "0xffu));" );
			const auto fp4
			    = emit( "cvt.rn.satfinite.relu.e2m1x2.f32 %byte, %f, %g;", "sm_120a" );
			expect_contains( fp4, "\n#include <cuda_fp4.h>\n" );
			expect_contains( fp4,
			    "kd_r6 = "
			    "kd_cvt_relu_e2m1x2(__nv_cvt_float2_to_fp4x2(make_float2(__uint_as_"
			    "float(kd_r1), __uint_as_float(kd_r0)), __NV_E2M1, "
			    "cudaRoundNearest));" );
			expect_contains(
			    emit( "cvt.rn.satfinite.e3m2x2.bf16x2 %k, %w;", "sm_120f" ),
			    "kd_r4 = __nv_cvt_bfloat16raw2_to_fp6x2(kd_bfloat162_raw(kd_r8), "
			    "__NV_E3M2, "
			    "cudaRoundNearest);" );
			expect_contains(
			    emit( "cvt.rn.satfinite.relu.bf16x2.e5m2x2 %w, %k;", "sm_120f" ),
			    "kd_r8 = "
			    "kd_cvt_relu_bf16x2(kd_cvt_satfinite_bf16x2(kd_bfloat162_bits(__nv_"
			    "cvt_fp8x2_to_bf162raw(kd_r4, __NV_E5M2))));" );
			expect_contains( emit( "cvt.rn.f16x2.e2m1x2 %w, %byte;", "sm_120a" ),
			    "kd_r8 = kd_half2_bits(__nv_cvt_fp4x2_to_halfraw2(kd_r6, "
			    "__NV_E2M1));" );
			expect_contains( emit( "cvt.rp.ue8m0x2.bf16x2 %k, %w;", "sm_120a" ),
			    "kd_r4 = __nv_cvt_bfloat162raw_to_e8m0x2(kd_bfloat162_raw(kd_r8), "
			    "__NV_NOSAT, "
			    "cudaRoundPosInf);" );
			expect_contains(
			    emit( "cvt.rz.satfinite.ue8m0x2.f32 %k, %f, %g;", "sm_120a" ),
			    "__NV_SATFINITE, cudaRoundZero);" );
			expect_contains( emit( "cvt.rn.bf16x2.ue8m0x2 %w, %k;", "sm_120a" ),
			    "kd_r8 = kd_bfloat162_bits(__nv_cvt_e8m0x2_to_bf162raw(kd_r4));" );
		}

		TEST( NarrowConvertRender, SpellsInstructionsWithoutIntrinsicsInAsm )
		{
			expect_contains( emit( "cvt.rn.satfinite.relu.scaled::n2::ue8m0.s2f6x2.f32 "
			                       "%k, %f, %g, %k;",
			                     "sm_120a" ),
			    "asm(\"cvt.rn.satfinite.relu.scaled::n2::ue8m0.s2f6x2.f32 %0, %1, %2, "
			    "%3;\" : \"=h\"(kd_r4) : \"r\"(kd_r0), \"r\"(kd_r1), \"h\"(kd_r4));" );
			expect_contains(
			    emit( "cvt.rs.satfinite.e4m3x4.f32 %w, {%f, %g, %f, %g}, %w;",
			        "sm_100a" ),
			    "asm(\"cvt.rs.satfinite.e4m3x4.f32 %0, {%1, %2, %3, %4}, %5;\" : "
			    "\"=r\"(kd_r8) : " );
			expect_contains(
			    emit( "cvt.rz.satfinite.relu.e2m1x2.f32 %byte, %f, %g;", "sm_107f" ),
			    "{ std::uint16_t kd_cvt_byte; asm(\"{ .reg .b8 kd_d; "
			    "cvt.rz.satfinite.relu.e2m1x2.f32 kd_d, %1, %2; mov.b16 %0, {kd_d, 0}; "
			    "}\" : "
			    "\"=h\"(kd_cvt_byte) : " );
			expect_contains(
			    emit( "cvt.rz.satfinite.relu.e2m1x2.f32 %byte, %f, %g;", "sm_107f" ),
			    "); kd_r6 = static_cast<std::uint8_t>(kd_cvt_byte); };" );
			expect_contains(
			    emit( "cvt.rn.satfinite.scaled::n1::ue8m0.e4m3x2.bf16x2 %k, %w, %byte;",
			        "sm_107f" ),
			    "asm(\"{ .reg .b8 kd_b1, kd_b1_high; mov.b16 {kd_b1, kd_b1_high}, %2; "
			    "cvt.rn.satfinite.scaled::n1::ue8m0.e4m3x2.bf16x2 %0, %1, kd_b1; }\" : "
			    "\"=h\"(kd_r4) : \"r\"(kd_r8), "
			    "\"h\"(static_cast<std::uint16_t>(kd_r6)));" );
			expect_contains( emit( "cvt.rz.relu.pzo.f16.f32 %k, %f;", "sm_107f" ),
			    "asm(\"cvt.rz.relu.pzo.f16.f32 %0, %1;\" : \"=h\"(kd_r4) : " );
		}

		TEST( NarrowConvertRender, UsesUe5m3AndRoundTowardZeroIntrinsics )
		{
			expect_contains(
			    emit( "cvt.rp.satfinite.ue5m3x2.f32 %k, %f, %g;", "sm_107f" ),
			    "kd_r4 = "
			    "__nv_cvt_float2_to_ue5m3x2(make_float2(__uint_as_float(kd_r1), "
			    "__uint_as_float(kd_r0)), __NV_SATFINITE, cudaRoundPosInf);" );
			expect_contains( emit( "cvt.rz.ue5m3x2.f16x2 %k, %w;", "sm_107f" ),
			    "kd_r4 = __nv_cvt_half2raw_to_ue5m3x2(kd_half2_raw(kd_r8), __NV_NOSAT, "
			    "cudaRoundZero);" );
			expect_contains( emit( "cvt.rn.bf16x2.ue5m3x2 %w, %k;", "sm_107f" ),
			    "kd_r8 = kd_bfloat162_bits(__nv_cvt_ue5m3x2_to_bf162raw(kd_r4));" );
			expect_contains(
			    emit( "cvt.rz.satfinite.e2m1x2.bf16x2 %byte, %w;", "sm_107f" ),
			    "kd_r6 = __nv_cvt_bfloat16raw2_to_fp4x2(kd_bfloat162_raw(kd_r8), "
			    "__NV_E2M1, "
			    "cudaRoundZero);" );
		}

		TEST( NarrowConvertRender, UsesExactTf32HelpersWithoutIntrinsics )
		{
			const auto away = emit( "cvt.rna.satfinite.tf32.f32 %r, %f;" );
			expect_contains( away, "kd_r5 = kd_cvt_tf32_rna_satfinite(kd_r0);" );
			expect_contains( away, "result - 0x2000u : result;" );
			const auto relu
			    = emit( "cvt.rz.satfinite.relu.tf32.f32 %r, %f;", "sm_100" );
			expect_contains( relu, "kd_r5 = kd_cvt_tf32_rz_satfinite_relu(kd_r0);" );
			expect_contains( relu, "return 0x7fffe000u;" );
			expect_contains( relu, "result = 0x7f7fe000u;" );
			expect_contains( emit( "cvt.rn.tf32.f32 %r, %f;", "sm_90" ),
			    "std::uint32_t result = (magnitude + 0xfffu + ((magnitude >> 13) & "
			    "1u)) & "
			    "0xffffe000u;" );
		}

		TEST( FloatConvertRender, WidensFloatingParametersNatively )
		{
			const auto readable = emit_parameters( ".param .f32 scale",
			    "ld.param.f32 %f, [scale];\n"
			    "cvt.f64.f32 %fd, %f;\n",
			    true );
			expect_contains( readable, "double fd = static_cast<double>(kd_p0);" );
			EXPECT_FALSE( readable.contains( "kd_fp_f32(kd_p0)" ) ) << readable;
		}
	}
}
