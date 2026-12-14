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
		    = ".reg .b32 %a, %b, %c, %d; .reg .b16 %h, %k, %l; .reg .f32 %f, %g; "
		      ".reg .f64 %fd; .reg .pred %p, %q; .reg .b8 %byte;\n";

		std::string module_text( std::string_view body, std::string_view version = "9.5",
		    std::string_view target = "sm_90" )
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
		    std::string_view target = "sm_90" )
		{
			SCOPED_TRACE( body );
			const auto text = module_text( body, version, target );
			const auto parsed = ptx::parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message << "\n" << text;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_FALSE( lifted ) << text;
			expect_span( lifted.error(), text, body, offending, message );
		}

		void expect_lifts( std::string_view body, std::string_view version = "9.5",
		    std::string_view target = "sm_90" )
		{
			SCOPED_TRACE( body );
			const auto parsed
			    = ptx::parse_module( module_text( body, version, target ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
		}

		ptx::instruction_operation decode( std::string_view body )
		{
			auto parsed = ptx::parse_module( module_text( body ) );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			return std::move( parsed->entries.front().instructions.front().operation );
		}

		ir::kernel lift_kernel( std::string_view body )
		{
			const auto parsed = ptx::parse_module( module_text( body ) );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			return std::move( lifted->kernels.front() );
		}

		std::string emit( std::string_view body, std::string_view target = "sm_90" )
		{
			const auto parsed = ptx::parse_module( module_text( body, "9.5", target ) );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			const auto emitted = cuda::emit_cuda( *lifted );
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

		TEST( HalfDecode, ReadsModifiersTypesAndOperands )
		{
			const auto fused = std::get<ptx::half_fused_multiply_add>(
			    decode( "fma.rn.ftz.relu.f16x2 %a, %b, %c, %d;" ) );
			EXPECT_TRUE( fused.modifiers.rounding );
			EXPECT_TRUE( fused.modifiers.flush_subnormals );
			EXPECT_TRUE( fused.modifiers.relu );
			EXPECT_FALSE( fused.modifiers.saturate );
			EXPECT_EQ(
			    fused.type, ( ptx::scalar_type{ ptx::type_class::half_pair, 32 } ) );

			const auto arithmetic = std::get<ptx::half_binary>(
			    decode( "sub.rn.ftz.sat.f16 %h, %k, %l;" ) );
			EXPECT_EQ( arithmetic.operation, ptx::half_binary_operation::subtract );
			EXPECT_TRUE( arithmetic.modifiers.rounding );
			EXPECT_TRUE( arithmetic.modifiers.flush_subnormals );
			EXPECT_TRUE( arithmetic.modifiers.saturate );

			// ptxas accepts .NaN on either side of .xorsign.abs.
			for ( const auto body : { "min.NaN.xorsign.abs.bf16x2 %a, %b, %c;",
			          "min.xorsign.abs.NaN.bf16x2 %a, %b, %c;" } )
			{
				const auto extremum = std::get<ptx::half_binary>( decode( body ) );
				EXPECT_EQ(
				    extremum.operation, ptx::half_binary_operation::minimum );
				EXPECT_TRUE( extremum.modifiers.propagate_nan );
				EXPECT_TRUE( extremum.modifiers.xor_sign_absolute );
				EXPECT_FALSE( extremum.modifiers.flush_subnormals );
				EXPECT_EQ( extremum.type,
				    ( ptx::scalar_type{ ptx::type_class::brain_float_pair, 32 } ) );
			}

			const auto tangent
			    = std::get<ptx::half_unary>( decode( "tanh.approx.bf16 %h, %k;" ) );
			EXPECT_EQ(
			    tangent.operation, ptx::half_unary_operation::hyperbolic_tangent );
			EXPECT_EQ( tangent.type,
			    ( ptx::scalar_type{ ptx::type_class::brain_float, 16 } ) );

			const auto packed = std::get<ptx::float_convert>(
			    decode( "cvt.rz.satfinite.relu.bf16x2.f32 %a, %f, %g;" ) );
			EXPECT_TRUE( packed.relu );
			EXPECT_TRUE( packed.saturate_finite );
			EXPECT_TRUE( packed.low_source.has_value() );
			EXPECT_EQ( packed.destination_type,
			    ( ptx::scalar_type{ ptx::type_class::brain_float_pair, 32 } ) );

			const auto set = std::get<ptx::compare_set>(
			    decode( "set.lt.bf16x2.bf16x2 %a, %b, %c;" ) );
			EXPECT_EQ( set.result_type,
			    ( ptx::scalar_type{ ptx::type_class::brain_float_pair, 32 } ) );
		}

		TEST( HalfDecode, RejectsUnsupportedSpellingsAtTheirSpans )
		{
			expect_parse_error( "fma.f16 %h, %h, %h, %h;", "fma.f16",
			    "expected rounding modifier in 'fma.f16'" );
			expect_parse_error( "tanh.f16 %h, %h;", "tanh.f16",
			    "expected approximation modifier in 'tanh.f16'" );
			expect_parse_error( "min.xorsign.f16 %h, %h, %h;", "min.xorsign.f16",
			    "expected modifier '.abs' in 'min.xorsign.f16'" );
			expect_parse_error(
			    "add.rz.f16 %h, %h, %h;", ".rz", "unsupported modifier '.rz'" );
			expect_parse_error(
			    "max.relu.f16 %h, %h, %h;", ".relu", "unsupported modifier '.relu'" );
			expect_parse_error( "fma.rn.sat.relu.f16 %h, %h, %h, %h;", ".relu",
			    "unsupported modifier '.relu'" );
			expect_parse_error(
			    "tanh.approx.ftz.f16 %h, %h;", ".ftz", "unsupported modifier '.ftz'" );
			expect_parse_error(
			    "set.lt.f64.f16 %fd, %h, %h;", ".f64", "unsupported modifier '.f64'" );
		}

		TEST( HalfLift, EnforcesTypesTargetsAndOperands )
		{
			expect_lift_error( "add.ftz.bf16 %h, %h, %h;", "add.ftz.bf16",
			    "'add.ftz.bf16' does not support type .bf16" );
			expect_lift_error( "neg.ftz.bf16 %h, %h;", "neg.ftz.bf16",
			    "'neg.ftz.bf16' does not support type .bf16" );
			expect_lift_error( "fma.rn.sat.bf16x2 %a, %a, %a, %a;", "fma.rn.sat.bf16x2",
			    "'fma.rn.sat.bf16x2' does not support type .bf16x2" );
			expect_lift_error( "add.bf16 %h, %h, %h;", "add.bf16",
			    "'add.bf16' requires sm_90 or newer", "9.5", "sm_89" );
			expect_lift_error( "tanh.approx.bf16x2 %a, %a;", "tanh.approx.bf16x2",
			    "'tanh.approx.bf16x2' requires sm_90 or newer", "9.5", "sm_89" );
			expect_lift_error( "min.xorsign.abs.f16 %h, %h, %h;", "min.xorsign.abs.f16",
			    "'min.xorsign.abs.f16' requires sm_86 or newer", "9.5", "sm_80" );
			expect_lift_error( "abs.f16 %h, %h;", "abs.f16",
			    "'abs.f16' requires PTX 6.5 or newer", "6.4", "sm_70" );
			expect_lift_error( "add.f16x2 %a, %a, %f;", "%f",
			    "expected a .f16x2 or 32-bit bit-size register" );
			expect_lift_error( "add.bf16 %h, %h, %a;", "%a",
			    "expected a .bf16 or 16-bit bit-size register" );
			expect_lift_error( "add.f16 %h, %h, 0;", "0",
			    "literal operands of type .f16 are unsupported" );
			expect_lifts( "min.ftz.NaN.xorsign.abs.f16x2 %a, %b, %c;", "9.5", "sm_86" );
			expect_lifts( "fma.rn.relu.bf16 %h, %k, %l, %h;", "9.5", "sm_80" );
			expect_lifts( "tanh.approx.f16x2 %a, %b;", "9.5", "sm_80" );
		}

		TEST( HalfLift, EnforcesCompareDestinations )
		{
			expect_lift_error( "setp.lt.f16 %p|%q, %h, %k;", "%q",
			    "'setp.f16' does not allow a second destination" );
			expect_lift_error( "set.lt.f32.f16 %a, %h, %k;", "set.lt.f32.f16",
			    "'set.lt.f32.f16' does not support type .f16" );
			expect_lift_error( "set.lt.ftz.bf16.f32 %h, %f, %g;", "set.lt.ftz.bf16.f32",
			    "'set.lt.ftz.bf16.f32' does not support type .f32" );
			expect_lift_error( "set.lt.u16.f16x2 %h, %a, %b;", "set.lt.u16.f16x2",
			    "'set.lt.u16.f16x2' does not support type .f16x2" );
			expect_lift_error( "setp.lt.bf16 %p, %h, %k;", "setp.lt.bf16",
			    "'setp.lt.bf16' requires sm_90 or newer", "9.5", "sm_89" );
			expect_lift_error( "set.lt.bf16.f32 %h, %f, %g;", "set.lt.bf16.f32",
			    "'set.lt.bf16.f32' requires sm_90 or newer", "9.5", "sm_89" );
			expect_lift_error( "set.lt.u32.f16 %a, %h, %k;", "set.lt.u32.f16",
			    "'set.lt.u32.f16' requires PTX 6.5 or newer", "6.4", "sm_70" );
			expect_lift_error( "set.lt.u32.f16 %h, %h, %k;", "%h",
			    "expected a 32-bit integer or bit-size register" );
			expect_lifts( "setp.lt.f16x2 %p, %a, %b;" );
			expect_lifts( "set.ltu.and.ftz.u16.f16 %h, %k, %l, !%p;" );
		}

		TEST( HalfLift, EnforcesConversionModifiersAndTargets )
		{
			expect_lift_error( "cvt.bf16.f32 %h, %f;", "cvt.bf16.f32",
			    "'cvt.bf16.f32' requires a floating-point rounding modifier" );
			expect_lift_error( "cvt.rni.bf16.f32 %h, %f;", ".rni",
			    "'cvt.bf16.f32' does not allow rounding modifier '.rni'" );
			expect_lift_error( "cvt.rn.f32.bf16 %f, %h;", ".rn",
			    "'cvt.f32.bf16' does not allow rounding modifier '.rn'" );
			expect_lift_error( "cvt.rn.bf16.bf16 %h, %k;", ".rn",
			    "'cvt.bf16.bf16' does not allow rounding modifier '.rn'" );
			expect_lift_error( "cvt.s32.bf16 %a, %h;", "cvt.s32.bf16",
			    "'cvt.s32.bf16' requires an integer rounding modifier" );
			expect_lift_error( "cvt.ftz.f64.bf16 %fd, %h;", ".ftz",
			    "'cvt.f64.bf16' does not allow modifier '.ftz'" );
			expect_lift_error( "cvt.rn.sat.bf16.f32 %h, %f;", ".sat",
			    "'cvt.bf16.f32' does not allow modifier '.sat'" );
			expect_lift_error( "cvt.relu.f16.f32 %h, %f;", "cvt.relu.f16.f32",
			    "'cvt.f16.f32' requires rounding modifier '.rn' or '.rz'" );
			expect_lift_error( "cvt.rm.relu.f16.f32 %h, %f;", ".rm",
			    "'cvt.f16.f32' does not allow rounding modifier '.rm'" );
			expect_lift_error( "cvt.rn.ftz.relu.bf16.f32 %h, %f;", ".ftz",
			    "'cvt.bf16.f32' does not allow modifier '.ftz'" );
			expect_lift_error( "cvt.rn.relu.f32.f64 %f, %fd;", "cvt.rn.relu.f32.f64",
			    "'cvt.relu.f32.f64' does not support type .f64" );
			expect_lift_error( "cvt.rn.sat.f16x2.f32 %a, %f, %g;", ".sat",
			    "'cvt.f16x2.f32' does not allow modifier '.sat'" );
			expect_lift_error( "cvt.rni.u8.bf16 %h, %k;", "%h",
			    "expected a 8-bit integer or bit-size register" );
			expect_lift_error( "cvt.rn.bf16.f32 %a, %f;", "%a",
			    "expected a .bf16 or 16-bit bit-size register" );
			expect_lift_error( "cvt.rn.bf16.s32 %h, %a;", "cvt.rn.bf16.s32",
			    "'cvt.bf16.s32' requires sm_90 or newer", "9.5", "sm_89" );
			expect_lift_error( "cvt.f32.bf16 %f, %h;", "cvt.f32.bf16",
			    "'cvt.f32.bf16' requires PTX 7.1 or newer", "7.0", "sm_80" );
			expect_lift_error( "cvt.rn.satfinite.f16x2.f32 %a, %f, %g;",
			    "cvt.rn.satfinite.f16x2.f32",
			    "'cvt.satfinite.f16x2.f32' requires PTX 8.1 or newer", "8.0", "sm_80" );
			expect_lifts( "cvt.rni.u8.bf16 %byte, %h;" );
			expect_lifts( "cvt.bf16.f16 %h, %k;" );
			expect_lifts( "cvt.rz.relu.satfinite.f16.f32 %h, %f;", "8.1", "sm_80" );
		}

		TEST( HalfLift, BuildsHalfPrecisionNodes )
		{
			const auto fused = lift_kernel( "fma.rn.ftz.relu.f16x2 %a, %b, %c, %d;" );
			const auto& multiply_add
			    = node<ir::half_fused_multiply_add>( fused, assigned( fused ) );
			EXPECT_EQ( multiply_add.format, ir::half_format::binary16 );
			EXPECT_TRUE( multiply_add.flush_subnormals );
			EXPECT_TRUE( multiply_add.relu );
			EXPECT_FALSE( multiply_add.saturate );
			EXPECT_EQ(
			    fused.expressions.at( assigned( fused ).index ).type, ir::width::b32 );

			const auto maximum = lift_kernel( "max.NaN.xorsign.abs.bf16 %h, %k, %l;" );
			const auto& extremum
			    = node<ir::half_extremum>( maximum, assigned( maximum ) );
			EXPECT_TRUE( extremum.maximum );
			EXPECT_EQ( extremum.format, ir::half_format::bfloat16 );
			EXPECT_TRUE( extremum.propagate_nan );
			EXPECT_TRUE( extremum.xor_sign_absolute );
			EXPECT_FALSE( extremum.flush_subnormals );

			const auto unary = lift_kernel( "abs.ftz.f16 %h, %k;" );
			const auto& absolute = node<ir::half_unary>( unary, assigned( unary ) );
			EXPECT_EQ( absolute.function, ir::half_function::absolute );
			EXPECT_TRUE( absolute.flush_subnormals );

			const auto compared = lift_kernel( "setp.ltu.ftz.f16x2 %p|%q, %a, %b;" );
			const auto& pair
			    = std::get<ir::assign_pair>( compared.statements.back().operation );
			for ( const auto value : { pair.first_value, pair.second_value } )
			{
				const auto& relation = node<ir::half_compare>( compared, value );
				EXPECT_EQ( relation.relation, ir::float_comparison::ltu );
				EXPECT_TRUE( relation.flush_subnormals );
				EXPECT_EQ( relation.format, ir::half_format::binary16 );
			}

			const auto relu = lift_kernel( "cvt.rn.relu.satfinite.bf16.f32 %h, %f;" );
			const auto& clamped = node<ir::float_relu>( relu, assigned( relu ) );
			EXPECT_EQ( clamped.format, ir::half_format::bfloat16 );
			const auto& finite = node<ir::float_saturate_finite>( relu, clamped.value );
			const auto& narrowed = node<ir::float_convert>( relu, finite.value );
			EXPECT_EQ( narrowed.result_format, ir::half_format::bfloat16 );
			EXPECT_EQ( narrowed.rounding, ir::conversion_rounding::nearest_even );
		}

		TEST( HalfEmit, RendersCudaHalfIntrinsics )
		{
			expect_contains( emit( "add.f16 %h, %k, %l;" ), "__hadd_rn(" );
			expect_contains( emit( "mul.sat.f16x2 %a, %b, %c;" ), "__hmul2_sat(" );
			expect_contains( emit( "sub.rn.bf16x2 %a, %b, %c;" ), "__hsub2_rn(" );
			expect_contains(
			    emit( "fma.rn.relu.bf16x2 %a, %b, %c, %d;" ), "__hfma2_relu(" );
			expect_contains( emit( "min.NaN.f16 %h, %k, %l;" ), "__hmin_nan(" );
			expect_contains( emit( "max.bf16x2 %a, %b, %c;" ), "__hmax2(" );
			expect_contains( emit( "neg.bf16 %h, %k;" ), "__hneg(" );
			expect_contains( emit( "tanh.approx.f16x2 %a, %b;" ), "h2tanh_approx(" );
			expect_contains( emit( "mul.ftz.f16 %h, %k, %l;" ), "half_mul_ftz(" );
			expect_contains(
			    emit( "fma.rn.ftz.sat.f16x2 %a, %b, %c, %d;" ), "half_fma_ftz_satx2(" );
			expect_contains(
			    emit( "max.xorsign.abs.f16 %h, %k, %l;" ), "half_max_xorsign_f16(" );
			// htanh_approx(bf16) is emulated through binary32 below sm_90.
			expect_contains( emit( "tanh.approx.bf16 %h, %k;" ),
			    "#error \"tanh.approx.bf16 requires sm_90 or newer\"" );
			expect_contains(
			    emit( "cvt.rn.bf16.f32 %h, %f;" ), "__float2bfloat16_rn(" );
			expect_contains(
			    emit( "cvt.rz.relu.f16x2.f32 %a, %f, %g;" ), "__float2half_rz(" );
			expect_contains( emit( "setp.lt.bf16 %p, %h, %k;" ), "__hlt(" );
			expect_contains( emit( "setp.gtu.f16 %p, %h, %k;" ), "__hgtu(" );
		}
	}
}
