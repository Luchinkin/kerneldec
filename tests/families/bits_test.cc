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
		    = ".reg .b32 %a, %b, %c, %d; .reg .b64 %x, %y; .reg .b16 %h; .reg .b8 %byte;\n";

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
			const auto offset = text.find( offending, text.find( "{\n" ) );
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

		TEST( BitsDecode, RejectsUnknownAndMisplacedModifiersAtTheirSpans )
		{
			expect_parse_error(
			    "prmt.b32.f8e %a, %b, %c, %d;", ".f8e", "unsupported modifier '.f8e'" );
			expect_parse_error(
			    "prmt.f4e.b32 %a, %b, %c, %d;", ".f4e", "unknown type '.f4e'" );
			expect_parse_error( "bfind.u32.shiftamt %a, %b;", ".shiftamt",
			    "unsupported modifier '.shiftamt'" );
			expect_parse_error(
			    "bmsk.sat.b32 %a, %b, %c;", ".sat", "unsupported modifier '.sat'" );
			expect_parse_error(
			    "szext.s32 %a, %b, %c;", "szext.s32", "expected mode in 'szext.s32'" );
			expect_parse_error(
			    "popc.b32.ftz %a, %b;", ".ftz", "unsupported modifier '.ftz'" );
		}

		TEST( BitsLift, EnforcesTypesVersionsAndTargets )
		{
			expect_lift_error( "popc.u32 %a, %b;", "popc.u32",
			    "'popc.u32' does not support type .u32" );
			expect_lift_error( "cnot.b8 %byte, %byte;", "cnot.b8",
			    "'cnot.b8' does not support type .b8" );
			expect_lift_error( "prmt.b64.f4e %x, %x, %y, %x;", "prmt.b64.f4e",
			    "'prmt.b64' does not support type .b64" );
			expect_lift_error( "bfe.b32 %a, %b, %c, %d;", "bfe.b32",
			    "'bfe.b32' does not support type .b32" );
			expect_lift_error( "bfi.u32 %a, %b, %c, %d, %a;", "bfi.u32",
			    "'bfi.u32' does not support type .u32" );
			expect_lift_error( "szext.wrap.b32 %a, %b, %c;", "szext.wrap.b32",
			    "'szext.wrap.b32' does not support type .b32" );
			expect_lift_error( "fns.b32 %a, %b, %c, %d;", "fns.b32",
			    "'fns.b32' requires PTX 6.0 or newer", "5.0", "sm_61" );
			expect_lift_error( "fns.b32 %a, %b, %c, %d;", "fns.b32",
			    "'fns.b32' requires sm_30 or newer", "9.5", "sm_20" );
			expect_lift_error( "szext.clamp.s32 %a, %b, %c;", "szext.clamp.s32",
			    "'szext.clamp.s32' requires PTX 7.6 or newer", "7.5", "sm_80" );
			expect_lift_error( "bmsk.wrap.b32 %a, %b, %c;", "bmsk.wrap.b32",
			    "'bmsk.wrap.b32' requires sm_70 or newer", "9.5", "sm_61" );
			expect_lift_error( "popc.b32 %a, %b;", "popc.b32",
			    "'popc.b32' requires sm_20 or newer", "9.5", "sm_13" );
		}

		TEST( BitsLift, RequiresThirtyTwoBitCountsAndFieldOperands )
		{
			for ( const auto body : { "popc.b64 %x, %y;", "clz.b64 %x, %y;",
			          "bfind.shiftamt.s64 %x, %y;", "bfe.u64 %x, %y, %x, %b;",
			          "bfi.b64 %x, %y, %x, %y, %c;", "szext.wrap.u32 %a, %b, %h;" } )
			{
				SCOPED_TRACE( body );
				const auto text = module_text( body );
				const auto parsed = ptx::parse_module( text );
				ASSERT_TRUE( parsed ) << parsed.error().message;
				EXPECT_FALSE( ptx::lift( *parsed ) );
			}
		}

		TEST( BitsLift, RejectsFieldImmediatesOutsideByteRange )
		{
			constexpr std::string_view message
			    = "bit field position and length immediates must be in the range "
			      "0..255";
			expect_lift_error( "bfe.u32 %a, %b, 256, 4;", "256", message );
			expect_lift_error( "bfe.s64 %x, %y, 4, -1;", "-1", message );
			expect_lift_error( "bfi.b32 %a, %b, %c, 0x100, 8;", "0x100", message );
			expect_lift_error( "bfi.b64 %x, %y, %x, 3, 300;", "300", message );
			for ( const auto body :
			    { "bfe.u32 %a, %b, 255, 255;", "bfi.b64 %x, %y, %x, 255, 0;" } )
			{
				SCOPED_TRACE( body );
				lift_kernel( body );
			}
		}

		TEST( BitsLift, LowersCountsToThirtyTwoBitResults )
		{
			const auto popc = lift_kernel( "popc.b64 %a, %x;" );
			const auto& count = node<ir::population_count>( popc, assigned( popc ) );
			EXPECT_EQ(
			    popc.expressions.at( assigned( popc ).index ).type, ir::width::b32 );
			EXPECT_EQ( popc.expressions.at( count.value.index ).type, ir::width::b64 );

			const auto bfind = lift_kernel( "bfind.s32 %a, %b;" );
			const auto& difference = node<ir::subtract>( bfind, assigned( bfind ) );
			EXPECT_EQ( node<ir::constant>( bfind, difference.left ).value, 31u );
			const auto& zeros
			    = node<ir::count_leading_zeros>( bfind, difference.right );
			node<ir::select>( bfind, zeros.value );

			const auto shift = lift_kernel( "bfind.shiftamt.u64 %a, %x;" );
			const auto& found = node<ir::select>( shift, assigned( shift ) );
			EXPECT_EQ(
			    node<ir::constant>( shift, found.when_true ).value, 0xffffffffu );
			node<ir::count_leading_zeros>( shift, found.when_false );

			const auto extract = lift_kernel( "bfe.s64 %x, %y, %a, 7;" );
			const auto& field
			    = node<ir::bit_field_extract>( extract, assigned( extract ) );
			EXPECT_TRUE( field.sign_extend );
			EXPECT_EQ(
			    extract.expressions.at( field.length.index ).type, ir::width::b32 );

			const auto permute = lift_kernel( "prmt.b32.ecr %a, %b, %c, %d;" );
			EXPECT_EQ( node<ir::byte_permute>( permute, assigned( permute ) ).mode,
			    ir::permute_mode::edge_clamp_right );
		}

		TEST( BitsRender, UsesCudaIntrinsicsForExactMatches )
		{
			expect_contains( emit( "popc.b32 %a, %b;" ),
			    "kd_r0 = static_cast<std::uint32_t>(__popc(kd_r1));" );
			expect_contains( emit( "popc.b64 %a, %x;" ),
			    "kd_r0 = static_cast<std::uint32_t>(__popcll(kd_r4));" );
			expect_contains( emit( "brev.b32 %a, %b;" ), "kd_r0 = __brev(kd_r1);" );
			expect_contains( emit( "brev.b64 %x, %y;" ),
			    "kd_r4 = static_cast<std::uint64_t>(__brevll(kd_r5));" );
			expect_contains( emit( "prmt.b32 %a, %b, %c, 0x3210;" ),
			    "kd_r0 = __byte_perm(kd_r1, kd_r2, 0x3210u);" );
			expect_contains( emit( "prmt.b32.f4e %a, %b, %c, 5;" ),
			    "kd_r0 = __byte_perm(kd_r1, kd_r2, 0x4321u);" );
			expect_contains( emit( "prmt.b32.b4e %a, %b, %c, %d;" ),
			    "kd_r0 = __byte_perm(kd_r1, kd_r2, static_cast<std::uint32_t>("
			    "0x123701267015670ull >> ((kd_r3 & 3u) * 16u)) & 0xffffu);" );
			expect_contains(
			    emit( "fns.b32 %a, %b, %c, -1;" ), "kd_r0 = __fns(kd_r1, kd_r2, -1);" );
			expect_contains( emit( "fns.b32 %a, %b, %c, -2147483648;" ),
			    "kd_r0 = __fns(kd_r1, kd_r2, -2147483647 - 1);" );
			expect_contains( emit( "fns.b32 %a, %b, %c, 2147483647;" ),
			    "kd_r0 = __fns(kd_r1, kd_r2, 2147483647);" );
		}

		TEST( BitsRender, UsesDefinedHelpersWhereNoIntrinsicMatches )
		{
			const auto clz = emit( "clz.b32 %a, %b;\nclz.b64 %a, %x;" );
			expect_contains( clz, "kd_r0 = kd_clz32(kd_r1);" );
			expect_contains( clz, "kd_r0 = kd_clz64(kd_r4);" );
			expect_contains( clz,
			    "static __device__ inline std::uint32_t kd_clz32(std::uint32_t x)\n{\n"
			    "    return x > 2147483647u ? 0u : "
			    "static_cast<std::uint32_t>(__clz(static_cast<int>(x)));\n}\n" );
			const auto permute
			    = emit( "prmt.b32 %a, %b, %c, %d;\nprmt.b32 %a, %b, %c, 0x8210;" );
			expect_contains( permute, "kd_r0 = kd_prmt(kd_r1, kd_r2, kd_r3);" );
			expect_contains(
			    permute, "kd_r0 = kd_prmt(kd_r1, kd_r2, std::uint32_t{33296u});" );
			expect_contains( emit( "fns.b32 %a, %b, %c, %d;" ),
			    "kd_r0 = kd_fns(kd_r1, kd_r2, kd_r3);" );
			expect_contains( emit( "bfe.s64 %x, %y, %a, %b;" ),
			    "kd_r4 = kd_bfe_s64(kd_r5, kd_r0, kd_r1);" );
			expect_contains( emit( "bfe.u32 %a, %b, 8, 4;" ),
			    "kd_r0 = kd_bfe_u32(kd_r1, std::uint32_t{8u}, std::uint32_t{4u});" );
			expect_contains( emit( "bfi.b64 %x, %y, %x, %a, %b;" ),
			    "kd_r4 = kd_bfi64(kd_r5, kd_r4, kd_r0, kd_r1);" );
			expect_contains( emit( "szext.clamp.s32 %a, %b, %c;" ),
			    "kd_r0 = kd_szext_clamp_s32(kd_r1, kd_r2);" );
			expect_contains( emit( "szext.wrap.u32 %a, %b, %c;" ),
			    "kd_r0 = kd_szext_wrap_u32(kd_r1, kd_r2);" );
			expect_contains( emit( "bmsk.clamp.b32 %a, %b, %c;" ),
			    "kd_r0 = kd_bmsk_clamp(kd_r1, kd_r2);" );
			expect_contains( emit( "bmsk.wrap.b32 %a, 1, 2;" ),
			    "kd_r0 = kd_bmsk_wrap(std::uint32_t{1u}, std::uint32_t{2u});" );
		}

		TEST( BitsRender, SpellsBitFindAndLogicalNotWithExistingNodes )
		{
			expect_contains( emit( "bfind.u32 %a, %b;" ),
			    "kd_r0 = std::uint32_t{31u} - kd_clz32(kd_r1);" );
			expect_contains( emit( "cnot.b32 %a, %b;" ),
			    "kd_r0 = ((kd_r1 == std::uint32_t{0u}) ? std::uint32_t{1u} : "
			    "std::uint32_t{0u});" );
		}
	}
}
