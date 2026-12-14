#include <kerneldec/cuda/emit.hh>
#include <kerneldec/ptx/lift.hh>
#include <kerneldec/ptx/module.hh>

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <variant>

namespace kerneldec
{
	namespace
	{
		// Registers %a-%d are variables 0-3, %x-%w 4-7, %h-%m 8-10, %p 11.
		constexpr std::uint32_t carry_variable = 12;

		std::string module_text( std::string_view body, std::string_view version = "9.5",
		    std::string_view target = "sm_80" )
		{
			return ".version " + std::string( version ) + "\n.target "
			    + std::string( target )
			    + "\n.address_size 64\n.visible .entry kernel(.param .u64 ptr)\n{\n"
			      ".reg .b32 %a, %b, %c, %d;\n.reg .b64 %x, %y, %z, %w;\n"
			      ".reg .b16 %h, %k, %m;\n.reg .pred %p;\n"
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
		    std::string_view target = "sm_80" )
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
		    std::string_view target = "sm_80" )
		{
			const auto parsed
			    = ptx::parse_module( module_text( body, version, target ) );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			return std::move( lifted->kernels.front() );
		}

		std::string emit_body( std::string_view body )
		{
			const auto parsed = ptx::parse_module( module_text( body ) );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			const auto emitted = cuda::emit_cuda( *lifted );
			EXPECT_TRUE( emitted ) << emitted.error().message;
			return *emitted;
		}

		template <typename Node>
		const Node& value_of( const ir::kernel& kernel, ir::expression_id id )
		{
			const auto* node
			    = std::get_if<Node>( &kernel.expressions.at( id.index ).operation );
			EXPECT_NE( node, nullptr );
			return *node;
		}

		bool reads_variable( const ir::kernel& kernel, std::uint32_t variable )
		{
			return std::ranges::any_of( kernel.expressions,
			    [ variable ]( const ir::expression& expression )
			    {
				    const auto* read
				        = std::get_if<ir::variable_read>( &expression.operation );
				    return read && read->variable.index == variable;
			    } );
		}

		void expect_contains( std::string_view output, std::string_view expected )
		{
			EXPECT_NE( output.find( expected ), std::string_view::npos )
			    << expected << "\nin:\n"
			    << output;
		}

		TEST( ArithmeticFamily, RejectsMalformedExtendedModifiersAtTheirSpans )
		{
			expect_parse_error( "mad.wide.cc.u32 %x, %a, %b, %x;", ".cc",
			    "unsupported modifier '.cc'" );
			expect_parse_error(
			    "mul.lo.cc.u32 %a, %b, %c;", ".cc", "unsupported modifier '.cc'" );
			expect_parse_error( "mad.lo.sat.s32 %a, %b, %c, %d;", ".sat",
			    "unsupported modifier '.sat'" );
			expect_parse_error(
			    "add.cc.sat.s32 %a, %b, %c;", ".sat", "unsupported modifier '.sat'" );
			expect_parse_error(
			    "add.sat.cc.s32 %a, %b, %c;", ".cc", "unsupported modifier '.cc'" );
			expect_parse_error( "madc.u32 %a, %b, %c, %d;", "madc.u32",
			    "expected multiply mode in 'madc.u32'" );
			expect_parse_error(
			    "madc.cc.lo.u32 %a, %b, %c, %d;", ".cc", "unsupported modifier '.cc'" );
			expect_parse_error(
			    "mul24.lo.sat.s32 %a, %b, %c;", ".sat", "unsupported modifier '.sat'" );
			expect_parse_error( "mad24.lo.sat.s32 %a, %b, %c, %d;", ".sat",
			    "unsupported modifier '.sat'" );
			expect_parse_error( "mul24.s32 %a, %b, %c;", "mul24.s32",
			    "expected multiply mode in 'mul24.s32'" );
			expect_parse_error( "dp2a.u32.u32 %a, %b, %c, %d;", "dp2a.u32.u32",
			    "expected dot product mode in 'dp2a.u32.u32'" );
			expect_parse_error( "dp4a.u32 %a, %b, %c, %d;", "dp4a.u32",
			    "expected operand type in 'dp4a.u32'" );
			expect_parse_error(
			    "div.rn.s32 %a, %b, %c;", ".rn", "unsupported modifier '.rn'" );
			expect_parse_error(
			    "rem.s32.sat %a, %b, %c;", ".sat", "unsupported modifier '.sat'" );
		}

		TEST( ArithmeticFamily, RejectsTypesOutsideEachIsaSection )
		{
			expect_lift_error( "add.sat.s16 %h, %k, %m;", "add.sat.s16",
			    "'add.sat.s16' does not support type .s16" );
			expect_lift_error( "clmad.lo.s64 %x, %y, %z, %w;", "clmad.lo.s64",
			    "'clmad.lo.s64' does not support type .s64" );
			expect_lift_error( "sub.sat.s64 %x, %y, %z;", "sub.sat.s64",
			    "'sub.sat.s64' does not support type .s64" );
			expect_lift_error( "mad.hi.sat.u32 %a, %b, %c, %d;", "mad.hi.sat.u32",
			    "'mad.hi.sat.u32' does not support type .u32" );
			expect_lift_error( "mad24.hi.sat.u32 %a, %b, %c, %d;", "mad24.hi.sat.u32",
			    "'mad24.hi.sat.u32' does not support type .u32" );
			expect_lift_error( "add.cc.u16 %h, %k, %m;", "add.cc.u16",
			    "'add.cc.u16' does not support type .u16" );
			expect_lift_error( "madc.hi.cc.s16 %h, %k, %m, %h;", "madc.hi.cc.s16",
			    "'madc.hi.cc.s16' does not support type .s16" );
			expect_lift_error( "mul24.lo.u64 %x, %y, %z;", "mul24.lo.u64",
			    "'mul24.lo.u64' does not support type .u64" );
			expect_lift_error( "dp4a.u32.s16 %a, %b, %h, %c;", "dp4a.u32.s16",
			    "'dp4a.u32.s16' does not support type .s16" );
			expect_lift_error( "div.b32 %a, %b, %c;", "div.b32",
			    "'div.b32' does not support type .b32" );
		}

		TEST( ArithmeticFamily, EnforcesVersionAndTargetNotesPerWidth )
		{
			lift_body(
			    "add.cc.u32 %a, %b, %c;\naddc.cc.s32 %a, %b, %c;", "2.3", "sm_10" );
			lift_body( "sub.cc.u64 %x, %y, %z;\nsubc.s64 %x, %y, %z;", "4.3", "sm_20" );
			lift_body( "mad.lo.cc.u32 %a, %b, %c, %d;\nmadc.hi.s32 %a, %b, %c, %d;",
			    "3.0", "sm_20" );
			lift_body( "dp4a.s32.u32 %a, %b, %c, %d;\ndp2a.hi.u32.s32 %a, %b, %c, %d;",
			    "5.0", "sm_61" );
			expect_lift_error( "addc.u64 %x, %y, %z;", "addc.u64",
			    "'addc.u64' requires PTX 4.3 or newer", "4.2", "sm_20" );
			expect_lift_error( "add.cc.u64 %x, %y, %z;", "add.cc.u64",
			    "'add.cc.u64' requires sm_20 or newer", "4.3", "sm_10" );
			expect_lift_error( "mad.lo.cc.u32 %a, %b, %c, %d;", "mad.lo.cc.u32",
			    "'mad.lo.cc.u32' requires PTX 3.0 or newer", "2.3", "sm_20" );
			expect_lift_error( "madc.lo.u32 %a, %b, %c, %d;", "madc.lo.u32",
			    "'madc.lo.u32' requires sm_20 or newer", "3.0", "sm_10" );
			expect_lift_error( "dp4a.u32.u32 %a, %b, %c, %d;", "dp4a.u32.u32",
			    "'dp4a.u32.u32' requires PTX 5.0 or newer", "4.3", "sm_20" );
			expect_lift_error( "dp2a.lo.s32.s32 %a, %b, %c, %d;", "dp2a.lo.s32.s32",
			    "'dp2a.lo.s32.s32' requires sm_61 or newer", "5.0", "sm_60" );
			lift_body( "clmad.lo.u64 %x, %y, %z, %w;", "9.3", "sm_80" );
			expect_lift_error( "clmad.hi.u64 %x, %y, %z, %w;", "clmad.hi.u64",
			    "'clmad.hi.u64' requires PTX 9.3 or newer", "9.2", "sm_80" );
			expect_lift_error( "clmad.lo.u64 %x, %y, %z, %w;", "clmad.lo.u64",
			    "'clmad.lo.u64' requires sm_80 or newer", "9.3", "sm_75" );
		}

		TEST( ArithmeticFamily, SharesOneHiddenCarryFlagAcrossAChain )
		{
			const auto kernel = lift_body( "@%p add.cc.u32 %a, %a, %b;\n"
			                               "madc.lo.cc.s64 %x, %y, %z, %x;\n"
			                               "subc.u32 %c, %c, %d;" );
			ASSERT_EQ( kernel.variables.size(), carry_variable + 1 );
			EXPECT_EQ( kernel.variables.back(), ir::width::b1 );
			ASSERT_EQ( kernel.statements.size(), 3u );
			ASSERT_TRUE( kernel.statements[ 0 ].guard );
			for ( const std::size_t index : { 0u, 1u } )
			{
				const auto* paired = std::get_if<ir::assign_with_carry>(
				    &kernel.statements[ index ].operation );
				ASSERT_NE( paired, nullptr );
				EXPECT_EQ( paired->carry.index, carry_variable );
				EXPECT_EQ( kernel.expressions.at( paired->carry_value.index ).type,
				    ir::width::b1 );
			}
			EXPECT_EQ(
			    std::get<ir::assign_with_carry>( kernel.statements[ 1 ].operation )
			        .destination.index,
			    4u );
			const auto* plain
			    = std::get_if<ir::assign>( &kernel.statements[ 2 ].operation );
			ASSERT_NE( plain, nullptr );
			EXPECT_EQ( plain->destination.index, 2u );
			value_of<ir::subtract>( kernel, plain->value );
			EXPECT_TRUE( reads_variable( kernel, carry_variable ) );
		}

		TEST( ArithmeticFamily, AllocatesNoCarryFlagWithoutCarryInstructions )
		{
			const auto kernel = lift_body( "div.s16 %h, %k, %m;\nrem.u64 %x, %y, %z;" );
			EXPECT_EQ( kernel.variables.size(), carry_variable );
			const auto& quotient = value_of<ir::divide>( kernel,
			    std::get<ir::assign>( kernel.statements[ 0 ].operation ).value );
			EXPECT_TRUE( quotient.signed_operands );
			const auto& rest = value_of<ir::remainder>( kernel,
			    std::get<ir::assign>( kernel.statements[ 1 ].operation ).value );
			EXPECT_FALSE( rest.signed_operands );
		}

		TEST( ArithmeticFamily, LowersSaturationAndDotProductsToExplicitNodes )
		{
			const auto kernel = lift_body( "add.sat.s32 %a, %b, %c;\n"
			                               "mad24.hi.sat.s32 %a, %b, %c, %d;\n"
			                               "dp2a.hi.u32.s32 %a, %b, %c, %d;" );
			for ( const std::size_t index : { 0u, 1u } )
			{
				const auto value
				    = std::get<ir::assign>( kernel.statements[ index ].operation )
				          .value;
				EXPECT_EQ(
				    kernel.expressions.at( value.index ).type, ir::width::b32 );
				const auto& saturated
				    = value_of<ir::saturate_signed>( kernel, value );
				EXPECT_EQ( kernel.expressions.at( saturated.value.index ).type,
				    ir::width::b64 );
			}
			const auto& dot = value_of<ir::dot_product>( kernel,
			    std::get<ir::assign>( kernel.statements[ 2 ].operation ).value );
			EXPECT_EQ( dot.mode, ir::dot_product_mode::two_way_high );
			EXPECT_FALSE( dot.left_signed );
			EXPECT_TRUE( dot.right_signed );
		}

		TEST( ArithmeticFamily, RendersCarryChainsWithBothValuesEvaluatedFirst )
		{
			const auto output
			    = emit_body( "@%p add.cc.u32 %a, %a, %b;\naddc.u32 %c, %c, %d;" );
			expect_contains( output, "    bool kd_r12{};\n" );
			expect_contains( output,
			    "    if (kd_r11) { const std::uint32_t kd_value = kd_r0 + kd_r1; "
			    "kd_r12 = (kd_r0 + kd_r1) < kd_r1; kd_r0 = kd_value; };\n" );
			expect_contains( output,
			    "    kd_r2 = (kd_r2 + kd_r3) + static_cast<std::uint32_t>(kd_r12);\n" );
		}

		TEST( ArithmeticFamily, RendersSubtractionCarryAsInvertedBorrow )
		{
			const auto output = emit_body( "sub.cc.u32 %a, %a, %b;\nsubc.cc.u32 %c, "
			                               "%c, %d;\nsubc.u32 %d, %d, %a;" );
			expect_contains( output,
			    "    { const std::uint32_t kd_value = kd_r0 - kd_r1; kd_r12 = kd_r0 >= "
			    "kd_r1; "
			    "kd_r0 = kd_value; };\n" );
			expect_contains( output,
			    "    { const std::uint32_t kd_value = (kd_r2 - kd_r3) - "
			    "static_cast<std::uint32_t>(!kd_r12); kd_r12 = "
			    "static_cast<bool>((kd_r2 >= kd_r3) "
			    "& ((kd_r2 - kd_r3) >= static_cast<std::uint32_t>(!kd_r12))); kd_r2 = "
			    "kd_value; };\n" );
			expect_contains( output,
			    "    kd_r3 = (kd_r3 - kd_r0) - "
			    "static_cast<std::uint32_t>(!kd_r12);\n" );
		}

		TEST( ArithmeticFamily, RendersTotalDivisionHelpersWithoutSignedArithmetic )
		{
			const auto output = emit_body( "div.s16 %h, %k, %m;\nrem.s16 %h, %k, %m;\n"
			                               "div.u64 %x, %y, %z;\nrem.u32 %a, %b, %c;" );
			expect_contains( output, "    kd_r8 = kd_sdiv16(kd_r9, kd_r10);\n" );
			expect_contains( output, "    kd_r8 = kd_srem16(kd_r9, kd_r10);\n" );
			expect_contains( output, "    kd_r4 = kd_udiv64(kd_r5, kd_r6);\n" );
			expect_contains( output, "    kd_r0 = kd_urem32(kd_r1, kd_r2);\n" );
			expect_contains( output,
			    "static __device__ inline std::uint16_t kd_sdiv16(std::uint16_t a, "
			    "std::uint16_t b)\n"
			    "{\n"
			    "    const std::uint32_t sa = 0u - (a >> 15u);\n"
			    "    const std::uint32_t sb = 0u - (b >> 15u);\n"
			    "    const std::uint16_t ma = static_cast<std::uint16_t>((a ^ sa) - "
			    "sa);\n"
			    "    const std::uint16_t mb = static_cast<std::uint16_t>((b ^ sb) - "
			    "sb);\n"
			    "    return b != 0u ? static_cast<std::uint16_t>(((ma / mb) ^ (sa ^ "
			    "sb)) - "
			    "(sa ^ sb)) : std::uint16_t{65535u};\n"
			    "}\n" );
			expect_contains( output,
			    "    return b != 0u ? static_cast<std::uint16_t>(((ma % mb) ^ sa) - "
			    "sa) : a;\n" );
			expect_contains( output,
			    "static __device__ inline std::uint64_t kd_udiv64(std::uint64_t a, "
			    "std::uint64_t b)\n"
			    "{\n"
			    "    return b != 0u ? static_cast<std::uint64_t>(a / b) : "
			    "std::uint64_t{18446744073709551615ull};\n"
			    "}\n" );
			expect_contains( output,
			    "    return b != 0u ? static_cast<std::uint32_t>(a % b) : a;\n" );
		}

		TEST( ArithmeticFamily, RendersSaturationAndDotProductHelpersOncePerVariant )
		{
			const auto output
			    = emit_body( "add.sat.s32 %a, %b, %c;\nsub.sat.s32 %a, %b, %c;\n"
			                 "dp4a.u32.s32 %a, %b, %c, %d;\n"
			                 "dp2a.hi.s32.u32 %a, %b, %c, %d;" );
			expect_contains( output,
			    "static __device__ inline std::uint32_t kd_sat_s32(std::uint64_t x)\n"
			    "{\n"
			    "    const std::uint64_t biased = x ^ 9223372036854775808ull;\n"
			    "    return biased < 9223372034707292160ull ? "
			    "std::uint32_t{2147483648u} : "
			    "biased > 9223372039002259455ull ? std::uint32_t{2147483647u} : "
			    "static_cast<std::uint32_t>(x);\n"
			    "}\n" );
			EXPECT_EQ( output.find( "kd_sat_s32(std::uint64_t" ),
			    output.rfind( "kd_sat_s32(std::uint64_t" ) );
			expect_contains( output, "    kd_r0 = kd_dp4a_us(kd_r1, kd_r2, kd_r3);\n" );
			expect_contains( output,
			    "        const std::uint32_t x = (a >> (8u * i)) & 255u;\n"
			    "        const std::uint32_t y = (((b >> (8u * i)) & 255u) ^ 128u) - "
			    "128u;\n" );
			expect_contains( output,
			    "        const std::uint32_t x = (((a >> (16u * i)) & 65535u) ^ "
			    "32768u) - "
			    "32768u;\n"
			    "        const std::uint32_t y = (b >> (8u * (i + 2u))) & 255u;\n" );
		}

		TEST( ArithmeticFamily, RendersCarrylessMultiplyAddHelpersPerHalf )
		{
			const auto kernel = lift_body( "clmad.hi.u64 %x, %y, %z, %w;" );
			const auto& product = value_of<ir::carryless_multiply_add>( kernel,
			    std::get<ir::assign>( kernel.statements[ 0 ].operation ).value );
			EXPECT_TRUE( product.high );
			const auto output = emit_body(
			    "clmad.lo.u64 %x, %y, %z, %w;\nclmad.hi.u64 %w, %x, %x, 5;\n"
			    "clmad.lo.u64 %y, %z, %w, %x;" );
			expect_contains(
			    output, "    kd_r4 = kd_clmad_lo64(kd_r5, kd_r6, kd_r7);\n" );
			expect_contains( output,
			    "    kd_r7 = kd_clmad_hi64(kd_r4, kd_r4, std::uint64_t{5ull});\n" );
			expect_contains( output,
			    "static __device__ inline std::uint64_t kd_clmad_lo64(std::uint64_t a, "
			    "std::uint64_t b, std::uint64_t c)\n"
			    "{\n"
			    "    for (std::uint32_t i = 0u; i < 64u; ++i)\n"
			    "    {\n"
			    "        if (((a >> i) & 1ull) != 0ull)\n"
			    "        {\n"
			    "            c ^= b << i;\n"
			    "        }\n"
			    "    }\n"
			    "    return c;\n"
			    "}\n" );
			expect_contains( output, "            c ^= b >> (64u - i);\n" );
			EXPECT_EQ( output.find( "kd_clmad_lo64(std::uint64_t" ),
			    output.rfind( "kd_clmad_lo64(std::uint64_t" ) );
		}
	}
}
