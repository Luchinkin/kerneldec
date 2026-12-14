#include <kerneldec/cuda/emit.hh>
#include <kerneldec/ptx/lift.hh>
#include <kerneldec/ptx/module.hh>

#include "cuda/render/context.hh"

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace kerneldec::cuda
{
	namespace
	{
		std::string readable( std::string_view registers, std::string_view body )
		{
			const auto text
			    = ".version 9.5\n.target sm_80\n.address_size 64\n"
			      ".visible .entry kernel(.param .u64 out, .param .u32 n)\n{\n"
			    + std::string( registers ) + std::string( body ) + "}\n";
			const auto parsed = ptx::parse_module( text );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			const auto output = emit_cuda( *lifted, { .readable = true } );
			EXPECT_TRUE( output ) << output.error().message;
			return output->substr( output->find( "{\n" ) );
		}

		TEST( ReadableExpression, DropsGroupingOnlyAtDelimitedUses )
		{
			const auto text = readable( ".reg .b32 %r<5>;\n.reg .b64 %rd<3>;\n",
			    "ld.param.u64 %rd1, [out];\nld.param.u32 %r1, [n];\n"
			    "add.u64 %rd2, %rd1, 8;\nadd.u32 %r2, %r1, 1;\n"
			    "st.global.u32 [%rd2], %r2;\nadd.u32 %r3, %r1, 2;\n"
			    "mul.lo.u32 %r4, %r3, 3;\nst.u32 [%rd1], %r4;\nret;\n" );
			EXPECT_TRUE( text.contains( "__cvta_global_to_generic(kd_p0 + 8u)) = "
			                            "kd_p1 + 1u;" ) )
			    << text;
			EXPECT_TRUE( text.contains( "(kd_p1 + 2u) * 3u" ) ) << text;
		}

		TEST( ReadableExpression, KeepsBothLoadsAroundAnAliasingStoreWithCompactAddresses )
		{
			const auto text = readable( ".reg .b32 %r<3>;\n.reg .b64 %rd1;\n",
			    "ld.param.u64 %rd1, [out];\nld.global.u32 %r1, [%rd1];\n"
			    "st.global.u32 [%rd1], 7;\nld.global.u32 %r2, [%rd1];\n"
			    "st.global.u32 [%rd1+4], %r1;\nst.global.u32 [%rd1+8], %r2;\nret;\n" );
			constexpr std::string_view load = "*kd_global<const std::uint32_t>(";
			const auto before = text.find( load );
			const auto store = text.find( "*kd_global<std::uint32_t>(" );
			ASSERT_NE( before, std::string::npos ) << text;
			ASSERT_NE( store, std::string::npos ) << text;
			const auto after = text.find( load, before + 1 );
			ASSERT_NE( after, std::string::npos ) << text;
			EXPECT_LT( before, store ) << text;
			EXPECT_LT( store, after ) << text;
			EXPECT_EQ( text.find( load, after + 1 ), std::string::npos ) << text;
		}

		TEST( ReadableExpression, AvoidsCastingAlreadyTypedStoreAndConversionValues )
		{
			const auto text = readable( ".reg .b64 %rd1;\n.reg .b32 %r<4>;\n",
			    "ld.param.u64 %rd1, [out];\nld.param.u32 %r1, [n];\n"
			    "st.release.cta.global.u32 [%rd1], 7;\n"
			    "st.release.cta.global.u32 [%rd1], %r1;\n"
			    "cvt.rzi.u32.f32 %r2, %r1;\nadd.u32 %r3, %r2, 1;\n"
			    "st.u32 [%rd1], %r3;\nret;\n" );
			EXPECT_TRUE( text.contains( "__nv_atomic_store_n(" ) ) << text;
			EXPECT_TRUE( text.contains( ", std::uint32_t{7u}, __NV_ATOMIC_RELEASE" ) )
			    << text;
			EXPECT_TRUE( text.contains( ", kd_p1, __NV_ATOMIC_RELEASE" ) ) << text;
			EXPECT_TRUE( text.contains( " = static_cast<std::uint32_t>(__float2uint_rz("
			                            "__uint_as_float(kd_p1))) + 1u;" ) )
			    << text;
		}

		TEST( ReadableExpression, KeepsFoldedArgumentWidthInVectorConstruction )
		{
			const auto text = readable( ".reg .b32 %r<3>;\n.reg .b64 %rd1;\n",
			    "ld.param.u64 %rd1, [out];\nld.param.u32 %r1, [n];\n"
			    "clz.b32 %r2, %r1;\nst.v2.b32 [%rd1], {%r2, %r1};\nret;\n" );
			EXPECT_TRUE( text.contains(
			    "make_uint2(static_cast<std::uint32_t>(kd_clz32(kd_p1)), kd_p1)" ) )
			    << text;
		}

		TEST( ReadableExpression, GroupsFoldedSumWhenElidingAnOperandCast )
		{
			constexpr auto type = ir::width::b32;
			ir::kernel kernel;
			kernel.variables = { type, type };
			kernel.expressions = { { type, ir::variable_read{ { 0 } } },
			    { type, ir::constant{ 2 } }, { type, ir::add{ { 0 }, { 1 } } },
			    { type, ir::variable_read{ { 1 } } } };
			const std::array<std::optional<ir::expression_id>, 4> reads{};
			const std::array<std::optional<ir::expression_id>, 2> replacements{
			    std::nullopt, ir::expression_id{ 2 } };
			render::readable_view view{};
			view.at_read = reads;
			view.at_variable = replacements;
			render::helper_registry helpers;
			std::string text;
			render::context renderer( kernel, "kd_", text, helpers );
			renderer.set_readable( view );
			renderer.cast( { 3 }, type );
			text += " * ";
			renderer.operand( { 0 } );
			EXPECT_EQ( text, "(kd_r0 + 2u) * kd_r0" );
		}

		TEST( ReadableExpression, SpellsUnitAndLargerCountedSteps )
		{
			const auto loop = []( std::string_view step )
			{
				return readable(
				    ".reg .pred %p<3>;\n.reg .b32 %r<4>;\n.reg .b64 %rd1;\n",
				    "ld.param.u32 %r3, [n];\nmov.u32 %r2, 0;\nmov.u32 %r1, 0;\n"
				    "setp.ge.u32 %p1, %r1, %r3;\n@%p1 bra DONE;\nLOOP:\n"
				    "add.u32 %r2, %r2, %r1;\nadd.u32 %r1, %r1, "
				        + std::string( step )
				        + ";\nsetp.lt.u32 %p2, %r1, %r3;\n@%p2 bra LOOP;\nDONE:\n"
				          "ld.param.u64 %rd1, [out];\nst.global.u32 [%rd1], "
				          "%r2;\nret;\n" );
			};
			const auto unit = loop( "1" );
			const auto stride = loop( "4" );
			EXPECT_TRUE( unit.contains( "; r1 < kd_p1; ++r1)" ) ) << unit;
			EXPECT_TRUE( stride.contains( "; r1 < kd_p1; r1 += 4u)" ) ) << stride;
		}

		TEST( ReadableExpression, ShortensLiteralsOnlyWhenTheOperationFixesTheirType )
		{
			constexpr auto narrow = ir::width::b32;
			constexpr auto wide = ir::width::b64;
			const std::array<std::optional<ir::expression_id>, 4> reads{};
			const std::array<std::optional<ir::expression_id>, 2> variables{};
			render::readable_view view{};
			view.at_read = reads;
			view.at_variable = variables;
			render::helper_registry helpers;

			const auto render = [ & ]( const ir::kernel& kernel, auto operation )
			{
				std::string text;
				render::context renderer( kernel, "kd_", text, helpers );
				renderer.set_readable( view );
				operation( renderer );
				return text;
			};

			ir::kernel wide_partner;
			wide_partner.variables = { wide };
			wide_partner.expressions
			    = { { wide, ir::variable_read{ { 0 } } }, { wide, ir::constant{ 4 } } };
			EXPECT_EQ( render( wide_partner, [ & ]( render::context& renderer )
			               { renderer.integer_binary( { 0 }, " + ", { 1 }, wide ); } ),
			    "kd_r0 + 4u" );
			EXPECT_EQ( render( wide_partner, [ & ]( render::context& renderer )
			               { renderer.integer_binary( { 1 }, " + ", { 0 }, wide ); } ),
			    "4u + kd_r0" );

			// Two narrow operands would compute the result at the wrong width.
			ir::kernel narrow_partner;
			narrow_partner.variables = { narrow, wide };
			narrow_partner.expressions = {
			    { narrow, ir::variable_read{ { 0 } } }, { wide, ir::constant{ 4 } } };
			EXPECT_EQ( render( narrow_partner, [ & ]( render::context& renderer )
			               { renderer.integer_binary( { 0 }, " + ", { 1 }, wide ); } ),
			    "kd_r0 + std::uint64_t{4ull}" );

			ir::kernel large;
			large.variables = { wide };
			large.expressions = { { wide, ir::variable_read{ { 0 } } },
			    { wide, ir::constant{ std::uint64_t{ 4294967296 } } } };
			EXPECT_EQ( render( large, [ & ]( render::context& renderer )
			               { renderer.integer_binary( { 0 }, " + ", { 1 }, wide ); } ),
			    "kd_r0 + std::uint64_t{4294967296ull}" );

			ir::kernel standalone;
			standalone.variables = { wide };
			standalone.expressions = { { wide, ir::constant{ 4 } } };
			EXPECT_EQ( render( standalone, [ & ]( render::context& renderer )
			               { renderer.value( { 0 } ); } ),
			    "std::uint64_t{4ull}" );
		}

		TEST( ReadableExpression, ShortensUnsignedComparisonsButNotNarrowOnes )
		{
			const std::array<std::optional<ir::expression_id>, 2> reads{};
			const std::array<std::optional<ir::expression_id>, 1> variables{};
			render::readable_view view{};
			view.at_read = reads;
			view.at_variable = variables;
			render::helper_registry helpers;

			const auto render = [ & ]( ir::width type, std::uint64_t bound )
			{
				ir::kernel kernel;
				kernel.variables = { type };
				kernel.expressions = { { type, ir::variable_read{ { 0 } } },
				    { type, ir::constant{ bound } } };
				std::string text;
				render::context renderer( kernel, "kd_", text, helpers );
				renderer.set_readable( view );
				renderer.binary( { 0 }, " <= ", { 1 } );
				return text;
			};
			EXPECT_EQ( render( ir::width::b32, 10 ), "kd_r0 <= 10u" );
			EXPECT_EQ( render( ir::width::b64, 10 ), "kd_r0 <= 10u" );
			EXPECT_EQ( render( ir::width::b64, 4294967296 ),
			    "kd_r0 <= std::uint64_t{4294967296ull}" );
			EXPECT_EQ( render( ir::width::b16, 10 ), "kd_r0 <= std::uint16_t{10u}" );
		}

		TEST( ReadableExpression, ShortensWideOffsetsAndUnsignedBounds )
		{
			const auto text = readable( ".reg .pred %p<3>;\n.reg .b32 %r<4>;\n"
			                            ".reg .b64 %rd<4>;\n",
			    "ld.param.u64 %rd1, [out];\nld.param.u32 %r1, [n];\n"
			    "add.u64 %rd2, %rd1, 4;\n"
			    "add.u64 %rd3, %rd2, 4294967296;\nst.u32 [%rd3], %r1;\n"
			    "setp.le.u32 %p1, %r1, 10;\nselp.u32 %r2, 1, 0, %p1;\n"
			    "st.u32 [%rd3], %r2;\n"
			    "setp.eq.u64 %p2, %rd2, 8;\nselp.u32 %r3, 1, 0, %p2;\n"
			    "st.u32 [%rd3], %r3;\nret;\n" );
			EXPECT_TRUE( text.contains( "kd_p0 + 4u" ) ) << text;
			EXPECT_TRUE( text.contains( "std::uint64_t{4294967296ull}" ) ) << text;
			EXPECT_TRUE( text.contains( "kd_p1 <= 10u" ) ) << text;
			EXPECT_TRUE( text.contains( "rd2 == 8u" ) ) << text;
		}

		TEST( ReadableExpression, OmitsOnlyUnusedInternalStorageWithoutRenumbering )
		{
			const auto parsed = ptx::parse_module(
			    ".version 9.5\n.target sm_80\n.address_size 64\n"
			    ".global .b8 _ZL6unused[1];\n.global .u32 _ZL4used;\n"
			    ".visible .global .u32 exported;\n.global .u32 initialized = 7;\n"
			    ".global .u32 indirect;\n.const .u64 pointer = generic(indirect);\n"
			    ".visible .entry kernel()\n{\nst.global.u32 [_ZL4used], "
			    "1;\nret;\n}\n" );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto text = emit_cuda( *lifted, { .readable = true } );
			const auto flat = emit_cuda( *lifted, { .readable = false } );
			ASSERT_TRUE( text ) << text.error().message;
			ASSERT_TRUE( flat ) << flat.error().message;
			EXPECT_FALSE( text->contains( "kd_g0" ) ) << *text;
			EXPECT_TRUE( flat->contains( "kd_g0[1];" ) ) << *flat;
			EXPECT_TRUE( flat->contains( "kd_g1[4];" ) ) << *flat;
			EXPECT_TRUE( text->contains( "kd_g1[4];" ) ) << *text;
			EXPECT_TRUE( text->contains( "exported[4];" ) ) << *text;
			EXPECT_TRUE( text->contains( "initialized[4] = " ) ) << *text;
			EXPECT_TRUE( text->contains( "indirect[4];" ) ) << *text;
		}
	}
}
