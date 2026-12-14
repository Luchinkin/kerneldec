// Packed set: recreated from PTX ISA 9.5; not executed on hardware (requires sm_107f).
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
		// Registers %a-%d are variables 0-3, %u 4, %f 5, %s 6.
		std::string module_text( std::string_view body, std::string_view version = "9.5",
		    std::string_view target = "sm_90" )
		{
			return ".version " + std::string( version ) + "\n.target "
			    + std::string( target )
			    + "\n.address_size 64\n.visible .entry kernel(.param .u64 ptr)\n{\n"
			      ".reg .b32 %a, %b, %c, %d;\n.reg .u32 %u;\n.reg .f16x2 %f;\n"
			      ".reg .s32 %s;\n.reg .f32 %x;\n"
			    + std::string( body ) + "\n}\n";
		}

		void expect_span( const std::string& text, std::string_view body,
		    const diagnostic& error, std::string_view offending, std::string_view message )
		{
			EXPECT_EQ( error.message, message );
			EXPECT_EQ( error.span.offset, text.find( body ) + body.find( offending ) );
			EXPECT_EQ( error.span.length, offending.size() );
		}

		void expect_parse_error(
		    std::string_view body, std::string_view offending, std::string_view message )
		{
			SCOPED_TRACE( body );
			const auto text = module_text( body );
			const auto parsed = ptx::parse_module( text );
			ASSERT_FALSE( parsed );
			expect_span( text, body, parsed.error(), offending, message );
		}

		void expect_lift_error( std::string_view body, std::string_view offending,
		    std::string_view message, std::string_view version = "9.5",
		    std::string_view target = "sm_90" )
		{
			SCOPED_TRACE( body );
			const auto text = module_text( body, version, target );
			const auto parsed = ptx::parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_FALSE( lifted );
			expect_span( text, body, lifted.error(), offending, message );
		}

		ir::kernel lift_body( std::string_view body, std::string_view version = "9.5",
		    std::string_view target = "sm_90" )
		{
			const auto parsed
			    = ptx::parse_module( module_text( body, version, target ) );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			return std::move( lifted->kernels.front() );
		}

		std::string emit_body( std::string_view body, std::string_view target = "sm_90" )
		{
			const auto parsed = ptx::parse_module( module_text( body, "9.5", target ) );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			const auto emitted = cuda::emit_cuda( *lifted );
			EXPECT_TRUE( emitted ) << emitted.error().message;
			return *emitted;
		}

		const ir::packed_integer& packed_value(
		    const ir::kernel& kernel, std::size_t index )
		{
			const auto value
			    = std::get<ir::assign>( kernel.statements.at( index ).operation ).value;
			EXPECT_EQ( kernel.expressions.at( value.index ).type, ir::width::b32 );
			const auto* node = std::get_if<ir::packed_integer>(
			    &kernel.expressions.at( value.index ).operation );
			EXPECT_NE( node, nullptr );
			return *node;
		}

		void expect_contains( std::string_view output, std::string_view expected )
		{
			EXPECT_NE( output.find( expected ), std::string_view::npos )
			    << expected << "\nin:\n"
			    << output;
		}

		TEST(
		    PackedIntegerFamily, RendersHalfLanesWithIntrinsicsThatCompileToTheInstruction )
		{
			const auto output
			    = emit_body( "add.u16x2 %a, %b, %c;\nadd.s16x2 %a, %b, %f;\n"
			                 "min.u16x2 %a, %b, %c;\nmin.s16x2 %a, %b, %c;\n"
			                 "max.u16x2 %a, %b, %c;\nmax.s16x2 %a, %b, %c;\n"
			                 "min.relu.s16x2 %a, %b, %c;\n"
			                 "max.s16x2.relu %f, %b, %c;\n"
			                 "min.relu.s32 %s, %u, -5;\nmax.s32.relu %a, %b, %c;" );
			expect_contains( output, "    kd_r0 = __vadd2(kd_r1, kd_r2);\n" );
			expect_contains( output, "    kd_r0 = __vadd2(kd_r1, kd_r5);\n" );
			expect_contains( output, "    kd_r0 = __vminu2(kd_r1, kd_r2);\n" );
			expect_contains( output, "    kd_r0 = __vmins2(kd_r1, kd_r2);\n" );
			expect_contains( output, "    kd_r0 = __vmaxu2(kd_r1, kd_r2);\n" );
			expect_contains( output, "    kd_r0 = __vmaxs2(kd_r1, kd_r2);\n" );
			expect_contains(
			    output, "    kd_r0 = __vimin_s16x2_relu(kd_r1, kd_r2);\n" );
			expect_contains(
			    output, "    kd_r5 = __vimax_s16x2_relu(kd_r1, kd_r2);\n" );
			expect_contains( output,
			    "    kd_r6 = static_cast<std::uint32_t>(__vimin_s32_relu("
			    "static_cast<std::int32_t>(kd_r4), "
			    "static_cast<std::int32_t>(std::uint32_t{4294967291u})));\n" );
			expect_contains( output,
			    "    kd_r0 = static_cast<std::uint32_t>(__vimax_s32_relu("
			    "static_cast<std::int32_t>(kd_r1), "
			    "static_cast<std::int32_t>(kd_r2)));\n" );
			EXPECT_EQ( output.find( "static __device__ inline" ), std::string::npos );
		}

		TEST( PackedIntegerFamily, LowersEachSpellingToOneLaneNode )
		{
			const auto kernel
			    = lift_body( "add.s8x4.sat %a, %b, %c;\nneg.s8x4 %a, %b;\n"
			                 "max.relu.s8x4 %a, %b, %c;\n"
			                 "add.sat.u32 %u, %s, 7;\nsub.u8x4 %a, %b, %c;",
			        "9.5", "sm_120f" );
			const auto& added = packed_value( kernel, 0 );
			EXPECT_EQ( added.operation, ir::packed_operation::add );
			EXPECT_EQ( added.lane_bits, 8 );
			EXPECT_TRUE( added.signed_lanes );
			EXPECT_TRUE( added.saturate );
			EXPECT_FALSE( added.relu );
			const auto& negated = packed_value( kernel, 1 );
			EXPECT_EQ( negated.operation, ir::packed_operation::negate );
			EXPECT_EQ( negated.left.index, negated.right.index );
			const auto& maximum = packed_value( kernel, 2 );
			EXPECT_TRUE( maximum.relu );
			EXPECT_FALSE( maximum.saturate );
			const auto& word = packed_value( kernel, 3 );
			EXPECT_EQ( word.lane_bits, 32 );
			EXPECT_FALSE( word.signed_lanes );
			EXPECT_TRUE( word.saturate );
			const auto& difference = packed_value( kernel, 4 );
			EXPECT_EQ( difference.operation, ir::packed_operation::subtract );
			EXPECT_FALSE( difference.signed_lanes );
			EXPECT_FALSE( difference.saturate );
		}

		TEST( PackedIntegerFamily, RendersByteLanesAndSaturatedHalvesWithExactHelpers )
		{
			const auto output
			    = emit_body( "add.sat.s8x4 %a, %b, %c;\nadd.s8x4.sat %d, %c, %b;\n"
			                 "neg.s8x4 %a, %b;\nadd.sat.u16x2 %a, %b, %c;\n"
			                 "min.relu.s8x4 %a, %b, %c;\nadd.sat.u32 %u, %u, 1;",
			        "sm_120f" );
			expect_contains( output, "    kd_r0 = kd_add_sat_s8x4(kd_r1, kd_r2);\n" );
			expect_contains( output, "    kd_r3 = kd_add_sat_s8x4(kd_r2, kd_r1);\n" );
			EXPECT_EQ( output.find( "kd_add_sat_s8x4(std::uint32_t" ),
			    output.rfind( "kd_add_sat_s8x4(std::uint32_t" ) );
			expect_contains( output,
			    "static __device__ inline std::uint32_t kd_add_sat_s8x4(std::uint32_t "
			    "a, "
			    "std::uint32_t b)\n"
			    "{\n"
			    "    std::uint32_t d = 0u;\n"
			    "    for (std::uint32_t i = 0u; i < 32u; i += 8u)\n"
			    "    {\n"
			    "        const std::int32_t x = static_cast<std::int32_t>(((a >> i) & "
			    "255u) ^ "
			    "128u) - 128;\n"
			    "        const std::int32_t y = static_cast<std::int32_t>(((b >> i) & "
			    "255u) ^ "
			    "128u) - 128;\n"
			    "        std::int32_t r = x + y;\n"
			    "        r = r < -128 ? -128 : r > 127 ? 127 : r;\n"
			    "        d |= (static_cast<std::uint32_t>(r) & 255u) << i;\n"
			    "    }\n"
			    "    return d;\n"
			    "}\n" );
			expect_contains( output, "    kd_r0 = kd_neg_s8x4(kd_r1);\n" );
			expect_contains( output,
			    "static __device__ inline std::uint32_t kd_neg_s8x4(std::uint32_t "
			    "a)\n" );
			expect_contains( output, "        std::int32_t r = -x;\n" );
			expect_contains( output, "    kd_r0 = kd_add_sat_u16x2(kd_r1, kd_r2);\n" );
			expect_contains( output,
			    "        const std::int32_t x = static_cast<std::int32_t>((a >> i) & "
			    "65535u);\n" );
			expect_contains(
			    output, "        r = r < 0 ? 0 : r > 65535 ? 65535 : r;\n" );
			expect_contains( output, "    kd_r0 = kd_min_relu_s8x4(kd_r1, kd_r2);\n" );
			expect_contains( output,
			    "        std::int32_t r = x < y ? x : y;\n"
			    "        r = r < 0 ? 0 : r;\n" );
			expect_contains( output, "\n#include <cuda/std/numeric>\n" );
			expect_contains( output,
			    "    kd_r4 = cuda::std::saturating_add<std::uint32_t>(kd_r4, "
			    "std::uint32_t{1u});\n" );
		}

		TEST( PackedIntegerFamily, PreservesPackedSetComparisonsAndUnsignedAliases )
		{
			using enum ir::packed_operation;
			constexpr std::pair<std::string_view, ir::packed_operation> comparisons[]{
			    { "eq", set_eq }, { "ne", set_ne }, { "lt", set_lt }, { "le", set_le },
			    { "gt", set_gt }, { "ge", set_ge }, { "lo", set_lo }, { "ls", set_ls },
			    { "hi", set_hi }, { "hs", set_hs } };
			for ( const auto& [ comparison, operation ] : comparisons )
			{
				for ( const std::string_view type :
				    { "u8x4", "s8x4", "u16x2", "s16x2" } )
				{
					const bool sign = type.front() == 's';
					const auto modifier = "." + std::string( comparison );
					const auto opcode
					    = "set" + modifier + "." + std::string( type );
					const auto body = opcode + " %f, %b, %c;";
					SCOPED_TRACE( opcode );
					if ( sign && operation >= set_lo )
					{
						expect_parse_error( body, modifier,
						    "unsupported modifier '" + modifier + "'" );
						continue;
					}
					const auto kernel = lift_body( body, "9.4", "sm_107f" );
					const auto& value = packed_value( kernel, 0 );
					EXPECT_EQ( value.operation, operation );
					EXPECT_EQ(
					    value.lane_bits, type.ends_with( "x4" ) ? 8 : 16 );
					EXPECT_EQ( value.signed_lanes, sign );
					EXPECT_FALSE( value.saturate );
					EXPECT_FALSE( value.relu );
					const auto output = emit_body( body, "sm_107f" );
					expect_contains( output,
					    "asm(\"" + opcode
					        + " %0, %1, %2;\" : \"=r\"(d) : \"r\"(a), "
					          "\"r\"(b));" );
					expect_contains( output,
					    "kd_r5 = kd_set_" + std::string( comparison ) + "_"
					        + std::string( type ) + "(kd_r1, kd_r2);" );
				}
			}
		}

		TEST( PackedIntegerFamily, RestrictsPackedSetToItsTargetModifiersAndRegisters )
		{
			expect_lift_error( "set.ge.s16x2 %a, %b, %c;", "set.ge.s16x2",
			    "'set.ge.s16x2' requires PTX 9.4 or newer", "9.3", "sm_100" );
			expect_lift_error( "set.lo.u8x4 %a, %b, %c;", "set.lo.u8x4",
			    "'set.lo.u8x4' requires target sm_107f", "9.5", "sm_120f" );
			expect_parse_error(
			    "set.eq.ftz.u16x2 %a, %b, %c;", ".ftz", "unsupported modifier '.ftz'" );
			expect_parse_error( "set.lt.and.s8x4 %a, %b, %c, %d;", ".and",
			    "unsupported modifier '.and'" );
			constexpr auto requirement = "expected a .b32 or .f16x2 register";
			expect_lift_error(
			    "set.ne.s8x4 %u, %b, %c;", "%u", requirement, "9.4", "sm_107f" );
			expect_lift_error(
			    "set.lt.u16x2 %a, %x, %c;", "%x", requirement, "9.4", "sm_107f" );
			expect_lift_error(
			    "set.hs.u8x4 %a, %b, 7;", "7", requirement, "9.4", "sm_107f" );
		}

		TEST( PackedIntegerFamily, EnforcesVersionArchitectureAndFamilyNotes )
		{
			lift_body(
			    "add.u16x2 %a, %b, %c;\nmax.relu.s32 %a, %b, %c;", "8.0", "sm_90" );
			expect_lift_error( "min.u16x2 %a, %b, %c;", "min.u16x2",
			    "'min.u16x2' requires PTX 8.0 or newer", "7.8", "sm_90" );
			expect_lift_error( "max.relu.s32 %a, %b, %c;", "max.relu.s32",
			    "'max.relu.s32' requires sm_90 or newer", "9.5", "sm_89" );
			lift_body(
			    "add.u8x4 %a, %b, %c;\nadd.sat.u32 %a, %b, %c;", "9.2", "sm_120f" );
			lift_body( "neg.s8x4 %a, %b;", "9.5", "sm_121f" );
			expect_lift_error( "add.u8x4 %a, %b, %c;", "add.u8x4",
			    "'add.u8x4' requires PTX 9.2 or newer", "9.1", "sm_120f" );
			expect_lift_error( "sub.sat.s8x4 %a, %b, %c;", "sub.sat.s8x4",
			    "'sub.sat.s8x4' requires target sm_107f or sm_120f", "9.5", "sm_120" );
			expect_lift_error( "add.sat.u16x2 %a, %b, %c;", "add.sat.u16x2",
			    "'add.sat.u16x2' requires target sm_107f or sm_120f", "9.5",
			    "sm_110f" );
		}

		TEST( PackedIntegerFamily, RequiresBitSizeRegistersForLaneFormats )
		{
			expect_lift_error(
			    "add.u16x2 %a, %b, 7;", "7", "expected a .b32 or .f16x2 register" );
			expect_lift_error(
			    "min.s16x2 %a, %u, %b;", "%u", "expected a .b32 or .f16x2 register" );
			expect_lift_error(
			    "max.u16x2 %s, %a, %b;", "%s", "expected a .b32 or .f16x2 register" );
			lift_body( "min.relu.s32 %u, %s, 3;" );
		}

		TEST( PackedIntegerFamily, RejectsCombinationsOutsideTheIsaAtTheirSpans )
		{
			expect_parse_error( "sub.u16x2 %a, %b, %c;", ".u16x2",
			    "'sub' does not support type .u16x2" );
			expect_parse_error(
			    "neg.u8x4 %a, %b;", ".u8x4", "'neg' does not support type .u8x4" );
			expect_parse_error(
			    "min.relu.u16x2 %a, %b, %c;", ".relu", "unsupported modifier '.relu'" );
			expect_parse_error(
			    "max.u32.relu %a, %b, %c;", ".relu", "unsupported modifier '.relu'" );
			expect_parse_error( "add.sat.u16x2.relu %a, %b, %c;", ".relu",
			    "unsupported modifier '.relu'" );
			expect_parse_error(
			    "neg.relu.s8x4 %a, %b;", ".relu", "unsupported modifier '.relu'" );
			expect_parse_error(
			    "add.cc.u16x2 %a, %b, %c;", ".cc", "unsupported modifier '.cc'" );
		}
	}
}
