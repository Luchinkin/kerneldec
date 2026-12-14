#include <kerneldec/cuda/emit.hh>
#include <kerneldec/ptx/lift.hh>
#include <kerneldec/ptx/module.hh>

#include <gtest/gtest.h>

#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

namespace kerneldec
{
	namespace
	{
		constexpr std::string_view registers = ".reg .b32 %a, %b, %c, %d; .reg .f32 %f;\n";

		std::string module_text( std::string_view body, std::string_view version = "9.5",
		    std::string_view target = "sm_80" )
		{
			return ".version " + std::string( version ) + "\n.target "
			    + std::string( target )
			    + "\n.address_size 64\n.visible .entry kernel(.param .u32 n)\n{\n"
			    + std::string( registers ) + std::string( body ) + "\n}\n";
		}

		// `marker` locates the offending text; the span starts there and has `length` bytes.
		void expect_span( const diagnostic& error, const std::string& text,
		    std::string_view marker, std::size_t length, std::string_view message )
		{
			EXPECT_EQ( error.message, message );
			const auto offset = text.find( marker, text.find( "{\n" ) );
			ASSERT_NE( offset, std::string::npos );
			EXPECT_EQ( error.span.offset, offset );
			EXPECT_EQ( error.span.length, length );
		}

		void expect_parse_error(
		    std::string_view body, std::string_view offending, std::string_view message )
		{
			const auto text = module_text( body );
			const auto parsed = ptx::parse_module( text );
			ASSERT_FALSE( parsed ) << text;
			expect_span( parsed.error(), text, offending, offending.size(), message );
		}

		void expect_parse_error_at( std::string_view body, std::string_view marker,
		    std::size_t length, std::string_view message )
		{
			const auto text = module_text( body );
			const auto parsed = ptx::parse_module( text );
			ASSERT_FALSE( parsed ) << text;
			expect_span( parsed.error(), text, marker, length, message );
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
			expect_span( lifted.error(), text, offending, offending.size(), message );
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

		template <typename Node> const Node& assigned_node( const ir::kernel& kernel )
		{
			const auto id
			    = std::get<ir::assign>( kernel.statements.back().operation ).value;
			const auto* value
			    = std::get_if<Node>( &kernel.expressions.at( id.index ).operation );
			EXPECT_NE( value, nullptr );
			return *value;
		}

		TEST( VideoDecode, RejectsInvalidSelectorsAtTheirSpans )
		{
			expect_parse_error( "vadd.u32.u32.u32 %a.b4, %b, %c;", ".b4",
			    "invalid video selector '.b4'" );
			expect_parse_error( "vadd.u32.u32.u32 %a, %b.h10, %c;", ".h10",
			    "invalid video selector '.h10'" );
			expect_parse_error( "vadd.u32.u32.u32.add %a.b0, %b, %c, %d;", ".b0",
			    "a destination selector cannot be combined with a secondary "
			    "operation" );
			expect_parse_error( "vmin.s32.s32.s32.max %a, %b, %c, %d.h0;", ".h0",
			    "a video selector is not allowed on operand c" );
			expect_parse_error( "vadd2.u32.u32.u32 %a, %b.b10, %c, %d;", ".b10",
			    "invalid video selector '.b10'" );
			expect_parse_error( "vadd2.u32.u32.u32 %a, %b.h4, %c, %d;", ".h4",
			    "invalid video selector '.h4'" );
			expect_parse_error( "vadd2.u32.u32.u32 %a.h01, %b, %c, %d;", ".h01",
			    "invalid video selector '.h01'" );
			expect_parse_error( "vadd4.u32.u32.u32 %a, %b, %c.b321, %d;", ".b321",
			    "invalid video selector '.b321'" );
			expect_parse_error( "vadd4.u32.u32.u32 %a, %b.b1024, %c, %d;", ".b1024",
			    "unsupported video selector '.b1024'" );
			expect_parse_error( "vmad.u32.u32.u32 %a.b0, %b, %c, %d;", ".b0",
			    "a video selector is not allowed on the vmad destination" );
		}

		TEST( VideoDecode, RejectsMissingAndConflictingModifiers )
		{
			expect_parse_error( "vshl.u32.u32.s32.clamp %a, %b, %c;",
			    "vshl.u32.u32.s32.clamp",
			    "expected shift amount type '.u32' in 'vshl.u32.u32.s32.clamp'" );
			expect_parse_error( "vshr.u32.u32.u32 %a, %b, %c;", "vshr.u32.u32.u32",
			    "expected shift mode in 'vshr.u32.u32.u32'" );
			expect_parse_error( "vadd.u32.u32.u32.clamp %a, %b, %c;", ".clamp",
			    "unsupported modifier '.clamp'" );
			expect_parse_error( "vset.u32.u32 %a, %b, %c;", "vset.u32.u32",
			    "expected comparison in 'vset.u32.u32'" );
			expect_parse_error( "vset.u32.u32.lt.sat %a, %b, %c;", ".sat",
			    "unsupported modifier '.sat'" );
			expect_parse_error( "vadd2.u32.u32.u32.sat.add %a, %b, %c, %d;", ".add",
			    "unsupported modifier '.add'" );
			expect_parse_error( "vset4.u32.u32.ne.max %a, %b, %c, %d;", ".max",
			    "unsupported modifier '.max'" );
			expect_parse_error( "vmad.u32.u32.u32.sat.po %a, %b, %c, %d;", ".po",
			    "unsupported modifier '.po'" );
		}

		TEST( VideoDecode, RestrictsMultiplyAddNegation )
		{
			expect_parse_error_at( "vmad.u32.u32.u32.po %a, %b, -%c, %d;", "-%c", 1,
			    "operand negation cannot be combined with '.po'" );
			expect_parse_error_at( "vmad.s32.s32.s32 %a, %b, -%c, -%d;", "-%d", 1,
			    "vmad negates either the product or operand c, not both" );
			expect_parse_error_at(
			    "vadd.u32.u32.u32 %a, -%b, %c;", "-%b", 1, "expected a symbol name" );
			EXPECT_TRUE( ptx::parse_module(
			    module_text( "vmad.s32.s32.s32 %a, -%b, -%c, -%d;" ) ) );
		}

		TEST( VideoDecode, RestrictsImmediatePositionsAndSelectors )
		{
			expect_parse_error(
			    "vadd.u32.u32.u32 11, %b, %c;", "11", "expected a symbol name" );
			expect_parse_error( "vadd.u32.u32.u32 %a, 5.b1, %c;", "5.b1",
			    "malformed floating-point literal" );
			expect_parse_error(
			    "vadd2.u32.u32.u32 %a, %b, 17, %d;", "17", "expected a symbol name" );
			expect_parse_error(
			    "vset4.u32.u32.ne %a, %b, %c, 19;", "19", "expected a symbol name" );
			expect_parse_error( "vmad.s32.s32.s32 %a, %b, -0x10000000000000000, %d;",
			    "0x10000000000000000", "integer literal exceeds 64 bits" );
			expect_lift_error( "vadd.u32.u32.u32 %a, %b, 0f3f800000;", "0f3f800000",
			    "floating-point literals require a floating-point or bit-size "
			    "instruction type" );
			expect_lift_error( "vmad.u32.u32.u32 %a, %b, %c, -1.5;", "-1.5",
			    "floating-point literals require a floating-point or bit-size "
			    "instruction type" );
		}

		TEST( VideoLift, TruncatesScalarSourcesBeforeInterpretingTheirSign )
		{
			const auto kernel = lift_kernel(
			    "vset.s32.u32.le.add %a, 0xffffffff80000000, +WARP_SZ, -1;" );
			const auto& set = assigned_node<ir::video_scalar>( kernel );
			const auto word = [ &kernel ]( ir::expression_id id )
			{
				const auto& expression = kernel.expressions.at( id.index );
				return std::get<ir::constant>( expression.operation ).value;
			};
			EXPECT_TRUE( set.left_signed );
			EXPECT_FALSE( set.right_signed );
			EXPECT_EQ( word( set.left ), 0x80000000u );
			EXPECT_EQ( word( set.right ), 32u );
			ASSERT_TRUE( set.addend );
			EXPECT_EQ( word( *set.addend ), 0xffffffffu );

			const auto product
			    = lift_kernel( "vmad.u32.u32.u32.po %a, -3, %b.h0, -5;" );
			const auto& mad = assigned_node<ir::video_multiply_add>( product );
			EXPECT_TRUE( mad.plus_one );
			EXPECT_FALSE( mad.negate_product );
			EXPECT_FALSE( mad.negate_addend );
			EXPECT_FALSE( mad.signed_result );
			EXPECT_TRUE( mad.left_signed );
			EXPECT_FALSE( mad.right_signed );
		}

		TEST( VideoLift, EnforcesTypesVersionsAndTargets )
		{
			expect_lift_error( "vadd.b32.u32.u32 %a, %b, %c;", "vadd.b32.u32.u32",
			    "'vadd.b32.u32.u32' does not support type .b32" );
			expect_lift_error( "vset.u32.s64.eq %a, %b, %c;", "vset.u32.s64.eq",
			    "'vset.u32.s64' does not support type .s64" );
			expect_lift_error( "vmad.u32.u16.u32 %a, %b, %c, %d;", "vmad.u32.u16.u32",
			    "'vmad.u32.u16.u32' does not support type .u16" );
			expect_lift_error( "vadd2.u32.u32.u32 %a, %b, %c, %d;", "vadd2.u32.u32.u32",
			    "'vadd2.u32.u32.u32' requires PTX 3.0 or newer", "2.3", "sm_20" );
			expect_lift_error( "vset4.s32.s32.lt %a, %b, %c, %d;", "vset4.s32.s32.lt",
			    "'vset4.s32.s32' requires sm_30 or newer", "3.0", "sm_20" );
			expect_lift_error( "vmax.u32.u32.u32 %a, %b, %c;", "vmax.u32.u32.u32",
			    "'vmax.u32.u32.u32' requires sm_20 or newer", "2.3", "sm_13" );
			const auto text = module_text( "vadd.u32.u32.u32 %a, %f, %c;" );
			const auto parsed = ptx::parse_module( text );
			ASSERT_TRUE( parsed );
			EXPECT_FALSE( ptx::lift( *parsed ) );
		}

		TEST( VideoLift, LowersScalarFormsToOneNode )
		{
			const auto kernel
			    = lift_kernel( "vadd.s32.u32.s32.sat.min %a, %b.b1, %c.h1, %d;" );
			const auto& value = assigned_node<ir::video_scalar>( kernel );
			EXPECT_EQ( value.operation, ir::video_operation::add );
			EXPECT_TRUE( value.destination_signed );
			EXPECT_FALSE( value.left_signed );
			EXPECT_TRUE( value.right_signed );
			EXPECT_TRUE( value.saturate );
			EXPECT_EQ( value.left_part, ir::video_part::b1 );
			EXPECT_EQ( value.right_part, ir::video_part::h1 );
			EXPECT_EQ( value.destination_part, ir::video_part::word );
			EXPECT_EQ( value.secondary, ir::video_secondary::minimum );
			EXPECT_TRUE( value.addend.has_value() );

			const auto merged
			    = lift_kernel( "vshr.u32.s32.u32.wrap %a.h1, %b, %c.b2, %d;" );
			const auto& shift = assigned_node<ir::video_scalar>( merged );
			EXPECT_EQ( shift.operation, ir::video_operation::shift_right );
			EXPECT_FALSE( shift.clamp_shift );
			EXPECT_EQ( shift.destination_part, ir::video_part::h1 );

			// vset's secondary comparison follows `atype` on hardware.
			const auto compare = lift_kernel( "vset.s32.u32.ge.max %a, %b, %c, %d;" );
			const auto& set = assigned_node<ir::video_scalar>( compare );
			EXPECT_EQ( set.relation, ir::comparison::sge );
			EXPECT_TRUE( set.destination_signed );
		}

		TEST( VideoLift, MultiplyAddSignExtendsWholeWords )
		{
			const auto kernel
			    = lift_kernel( "vmad.u32.u32.u32.shr7 %a, -%b, %c.h0, %d;" );
			const auto& value = assigned_node<ir::video_multiply_add>( kernel );
			EXPECT_TRUE( value.left_signed );
			EXPECT_FALSE( value.right_signed );
			EXPECT_TRUE( value.negate_product );
			EXPECT_FALSE( value.negate_addend );
			EXPECT_EQ( value.shift, 7 );
			EXPECT_TRUE( value.signed_result );

			const auto unsigned_kernel
			    = lift_kernel( "vmad.u32.u32.u32 %a, -%b, -%c, -%d;" );
			const auto& plain
			    = assigned_node<ir::video_multiply_add>( unsigned_kernel );
			EXPECT_FALSE( plain.negate_product );
			EXPECT_TRUE( plain.negate_addend );
		}

		TEST( VideoLift, SimdSelectorsBecomeBytePermutes )
		{
			const auto pair
			    = lift_kernel( "vmin2.s32.u32.u32.add %a.h1, %b.h03, %c, %d;" );
			const auto& two = assigned_node<ir::video_simd>( pair );
			EXPECT_EQ( two.lanes, 2 );
			EXPECT_EQ( two.mask, 2 );
			EXPECT_TRUE( two.accumulate );
			EXPECT_EQ( two.left_select, 0x1076 );
			EXPECT_EQ( two.right_select, 0x7654 );

			const auto quad
			    = lift_kernel( "vset4.u32.s32.ne %a.b30, %b, %c.b0765, %d;" );
			const auto& four = assigned_node<ir::video_simd>( quad );
			EXPECT_EQ( four.lanes, 4 );
			EXPECT_EQ( four.mask, 9 );
			EXPECT_EQ( four.relation, ir::comparison::ne );
			EXPECT_EQ( four.left_select, 0x3210 );
			EXPECT_EQ( four.right_select, 0x0765 );
		}

		TEST( VideoEmit, UsesSimdIntrinsicsOnlyWhereExact )
		{
			expect_contains( emit( "vadd2.u32.s32.u32 %a, %b, %c, %d;" ),
			    "kd_r0 = __vadd2(kd_r1, kd_r2);" );
			expect_contains( emit( "vsub4.s32.s32.s32.sat %a, %b, %c, %d;" ),
			    "kd_r0 = __vsubss4(kd_r1, kd_r2);" );
			expect_contains( emit( "vavrg2.u32.u32.u32.sat %a, %b, %c, %d;" ),
			    "kd_r0 = __vavgu2(kd_r1, kd_r2);" );
			expect_contains( emit( "vset4.s32.s32.lt %a, %b, %c, %d;" ),
			    "kd_r0 = __vsetlts4(kd_r1, kd_r2);" );
			expect_contains( emit( "vset2.u32.u32.eq %a, %b, %c, %d;" ),
			    "kd_r0 = __vseteq2(kd_r1, kd_r2);" );
			expect_contains( emit( "vabsdiff4.u32.u32.u32.add %a, %b, %c, %a;" ),
			    "kd_r0 = (kd_r0 + __vsadu4(kd_r1, kd_r2));" );
			expect_contains( emit( "vmin2.s32.s32.s32 %a.h0, %b, %c, %d;" ),
			    "kd_r0 = ((__vmins2(kd_r1, kd_r2) & 0xffffu) | (kd_r3 & "
			    "0xffff0000u));" );
			expect_contains( emit( "vmax4.u32.u32.u32 %a, %b.b0123, %c, %d;" ),
			    "kd_r0 = __vmaxu4(__byte_perm(kd_r1, kd_r2, 0x123u), kd_r2);" );
		}

		TEST( VideoEmit, UsesExactHelpersOtherwise )
		{
			const auto saturated = emit( "vadd2.s32.u32.s32.sat %a, %b, %c, %d;" );
			expect_contains(
			    saturated, "kd_r0 = kd_vadd2(kd_r1, kd_r2, false, true, true, true);" );
			expect_contains(
			    saturated, "static __device__ inline std::uint32_t kd_vadd2(" );
			expect_contains(
			    saturated, "static __device__ inline std::int32_t kd_video_lane16(" );
			expect_contains( emit( "vabsdiff4.s32.s32.s32.sat %a, %b, %c, %d;" ),
			    "kd_r0 = kd_vabsdiff4(kd_r1, kd_r2, true, true, true, true);" );
			expect_contains( emit( "vset2.u32.s32.gt %a, %b, %c, %d;" ),
			    "kd_r0 = kd_vset2_gt(kd_r1, kd_r2, false, true);" );
			expect_contains( emit( "vadd4.u32.u32.u32.add %a.b20, %b, %c, %d;" ),
			    "kd_r0 = (kd_r3 + kd_vadd4_sum(kd_r1, kd_r2, false, false, 0x5u));" );
		}

		TEST( VideoEmit, ComposesScalarHelpers )
		{
			expect_contains( emit( "vadd.u32.s32.u32 %a, -1, 0x100000001;" ),
			    "kd_video_s32(std::uint32_t{4294967295u}) + "
			    "kd_video_u32(std::uint32_t{1u})" );
			expect_contains( emit( "vadd.u32.u32.u32 %a, %b, %c;" ),
			    "kd_r0 = static_cast<std::uint32_t>((kd_video_u32(kd_r1) + "
			    "kd_video_u32(kd_r2)));" );
			expect_contains( emit( "vsub.s32.s32.s32.sat %a.b1, %b.h0, %c.b3, %d;" ),
			    "kd_r0 = kd_video_insert8(kd_video_limit((kd_video_s16(kd_r1, 0u) - "
			    "kd_video_s8(kd_r2, 3u)), 127ll), kd_r3, 1u);" );
			expect_contains( emit( "vmax.u32.s32.u32.min %a, %b, %c, %d;" ),
			    "kd_r0 = static_cast<std::uint32_t>(kd_video_umin(kd_video_max("
			    "kd_video_s32(kd_r1), kd_video_u32(kd_r2)), kd_video_u32(kd_r3)));" );
			expect_contains( emit( "vadd.u32.u32.u32.max %a, %b, %c, %d;" ),
			    "kd_r0 = static_cast<std::uint32_t>(kd_video_max(kd_video_u33("
			    "static_cast<std::uint32_t>((kd_video_u32(kd_r1) + "
			    "kd_video_u32(kd_r2)))), "
			    "kd_video_u32(kd_r3)));" );
			expect_contains( emit( "vshl.s32.u32.u32.sat.wrap %a, %b, %c.b1;" ),
			    "kd_r0 = static_cast<std::uint32_t>(kd_video_clamp(kd_video_wrap34("
			    "kd_video_shl(kd_video_u32(kd_r1), static_cast<std::uint32_t>("
			    "kd_video_u8(kd_r2, 1u)) & 31u)), -2147483648ll, 2147483647ll));" );
			expect_contains( emit( "vset.u32.u32.le.add %a, %b.h1, %c, %d;" ),
			    "kd_r0 = (static_cast<std::uint32_t>(static_cast<std::int64_t>("
			    "kd_video_u16(kd_r1, 1u) <= kd_video_u32(kd_r2))) + kd_r3);" );
			expect_contains( emit( "vmad.u32.u32.u32.sat.shr15 %a, %b.h0, %c.h0, %d;" ),
			    "kd_r0 = static_cast<std::uint32_t>(kd_video_limit(kd_video_shr(("
			    "kd_video_u16(kd_r1, 0u) * kd_video_u16(kd_r2, 0u) + "
			    "kd_video_s32(kd_r3)), "
			    "15u), 4294967295ll));" );
		}
	}
}
