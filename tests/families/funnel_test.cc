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
		    = ".reg .b32 %a, %b, %c, %d; .reg .s32 %s; "
		      ".reg .b64 %x; .reg .b16 %h; .reg .f32 %f;\n";

		std::string module_text( std::string_view body, std::string_view version = "9.5",
		    std::string_view target = "sm_80" )
		{
			return ".version " + std::string( version ) + "\n.target "
			    + std::string( target )
			    + "\n.address_size 64\n.visible .entry kernel(.param .u32 n)\n{\n"
			    + std::string( registers ) + std::string( body ) + "\n}\n";
		}

		void expect_span( const diagnostic& error, const std::string& text,
		    std::string_view offending, std::string_view message )
		{
			EXPECT_EQ( error.message, message );
			const auto offset
			    = text.find( offending, text.find( "{\n" ) + 2 + registers.size() );
			ASSERT_NE( offset, std::string::npos );
			EXPECT_EQ( error.span.offset, offset );
			EXPECT_EQ( error.span.length, offending.size() );
		}

		void expect_parse_error(
		    std::string_view body, std::string_view offending, std::string_view message )
		{
			const auto text = module_text( body );
			const auto parsed = ptx::parse_module( text );
			ASSERT_FALSE( parsed ) << text;
			expect_span( parsed.error(), text, offending, message );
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
			expect_span( lifted.error(), text, offending, message );
		}

		ir::kernel lift_kernel( std::string_view body )
		{
			const auto parsed = ptx::parse_module( module_text( body ) );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			return std::move( lifted->kernels.front() );
		}

		std::string emit( std::string_view body )
		{
			const auto parsed = ptx::parse_module( module_text( body ) );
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

		TEST( FunnelDecode, RequiresDirectionAndModeModifiers )
		{
			expect_parse_error( "shf.b32 %a, %b, %c, %d;", "shf.b32",
			    "expected direction in 'shf.b32'" );
			expect_parse_error( "shf.l.b32 %a, %b, %c, %d;", "shf.l.b32",
			    "expected mode in 'shf.l.b32'" );
			expect_parse_error(
			    "shf.x.wrap.b32 %a, %b, %c, %d;", ".x", "unsupported modifier '.x'" );
			expect_parse_error( "shf.r.sat.b32 %a, %b, %c, %d;", ".sat",
			    "unsupported modifier '.sat'" );
			expect_parse_error( "shf.clamp.l.b32 %a, %b, %c, %d;", ".clamp",
			    "unsupported modifier '.clamp'" );
			expect_parse_error( "shf.l.wrap.b32.cc %a, %b, %c, %d;", ".cc",
			    "unsupported modifier '.cc'" );
		}

		TEST( FunnelLift, EnforcesTypesOperandsVersionsAndTargets )
		{
			expect_lift_error( "shf.l.clamp.u32 %a, %b, %c, %d;", "shf.l.clamp.u32",
			    "'shf.l.clamp.u32' does not support type .u32" );
			expect_lift_error( "shf.r.wrap.b64 %x, %x, %x, %a;", "shf.r.wrap.b64",
			    "'shf.r.wrap.b64' does not support type .b64" );
			expect_lift_error( "shf.l.wrap.b32 %a, %b, %c, %d;", "shf.l.wrap.b32",
			    "'shf.l.wrap.b32' requires PTX 3.1 or newer", "3.0", "sm_30" );
			expect_lift_error( "shf.r.clamp.b32 %a, %b, %c, %d;", "shf.r.clamp.b32",
			    "'shf.r.clamp.b32' requires sm_32 or newer", "9.5", "sm_30" );
			expect_lift_error( "shf.l.clamp.b32 %a, %b, %c, %h;", "%h",
			    "expected a 32-bit integer or bit-size register" );
			expect_lift_error( "shf.l.clamp.b32 %a, %b, %c, %f;", "%f",
			    "expected a 32-bit integer or bit-size register" );
			expect_lift_error(
			    "shf.l.clamp.b32 %a, %x, %c, %d;", "%x", "expected a 32-bit register" );
			lift_kernel( "shf.l.clamp.b32 %f, %f, %c, %s;" );
		}

		TEST( FunnelLift, LowersToOneFunnelShiftNode )
		{
			const auto kernel
			    = lift_kernel( "shf.r.wrap.b32 %d, %a, %b, 0x100000021;" );
			const auto& assigned
			    = std::get<ir::assign>( kernel.statements.back().operation );
			EXPECT_EQ( assigned.destination.index, 3u );
			const auto& shifted = kernel.expressions.at( assigned.value.index );
			EXPECT_EQ( shifted.type, ir::width::b32 );
			const auto& node = std::get<ir::funnel_shift>( shifted.operation );
			EXPECT_EQ( node.direction, ir::funnel_direction::right );
			EXPECT_FALSE( node.clamp );
			EXPECT_EQ( std::get<ir::variable_read>(
			               kernel.expressions.at( node.low.index ).operation )
			               .variable.index,
			    0u );
			EXPECT_EQ( std::get<ir::variable_read>(
			               kernel.expressions.at( node.high.index ).operation )
			               .variable.index,
			    1u );
			// ptxas keeps the low 32 bits of a wider immediate amount.
			EXPECT_EQ( std::get<ir::constant>(
			               kernel.expressions.at( node.shift.index ).operation )
			               .value,
			    33u );
		}

		TEST( FunnelRender, UsesTheMatchingFunnelShiftIntrinsic )
		{
			expect_contains( emit( "shf.l.wrap.b32 %d, %a, %b, %c;" ),
			    "kd_r3 = __funnelshift_l(kd_r0, kd_r1, kd_r2);" );
			expect_contains( emit( "shf.l.clamp.b32 %d, %a, %b, %c;" ),
			    "kd_r3 = __funnelshift_lc(kd_r0, kd_r1, kd_r2);" );
			expect_contains( emit( "shf.r.wrap.b32 %d, %a, %a, %s;" ),
			    "kd_r3 = __funnelshift_r(kd_r0, kd_r0, kd_r4);" );
			expect_contains( emit( "shf.r.clamp.b32 %d, 7, %b, 40;" ),
			    "kd_r3 = __funnelshift_rc(std::uint32_t{7u}, kd_r1, "
			    "std::uint32_t{40u});" );
		}
	}
}
