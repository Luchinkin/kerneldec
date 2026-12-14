#include <kerneldec/cuda/emit.hh>
#include <kerneldec/ptx/lift.hh>
#include <kerneldec/ptx/module.hh>

#include <gtest/gtest.h>

#include <string>
#include <string_view>
#include <variant>

namespace kerneldec
{
	namespace
	{
		std::string module_text( std::string_view body, std::string_view target,
		    std::string_view version = "9.5" )
		{
			return ".version " + std::string( version ) + "\n.target "
			    + std::string( target )
			    + "\n.address_size 64\n.visible .entry kernel()\n{\n"
			      ".reg .b32 %r, %s; .reg .f32 %f; .reg .pred %p, %q;\n"
			    + std::string( body ) + "\n}\n";
		}

		std::expected<std::string, diagnostic> decompile( std::string_view body,
		    std::string_view target, std::string_view version = "9.5" )
		{
			const auto parsed
			    = ptx::parse_module( module_text( body, target, version ) );
			if ( !parsed )
			{
				return std::unexpected( parsed.error() );
			}
			const auto lifted = ptx::lift( *parsed );
			if ( !lifted )
			{
				return std::unexpected( lifted.error() );
			}
			return cuda::emit_cuda( *lifted );
		}

		TEST( Legacy, LowersSm1xMadAsFlushedFusedMultiplyAdd )
		{
			const auto parsed = ptx::parse_module(
			    module_text( "mad.ftz.sat.f32 %f, %f, %f, %f;", "sm_13" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& value = std::get<ptx::legacy_multiply_add>(
			    parsed->entries.front().instructions.front().operation );
			EXPECT_TRUE( value.flush_subnormals );
			EXPECT_TRUE( value.saturate );
			const auto plain = decompile( "mad.f32 %f, %f, %f, %f;", "sm_13" );
			ASSERT_TRUE( plain ) << plain.error().message;
			const auto fused = decompile( "fma.rn.ftz.f32 %f, %f, %f, %f;", "sm_20" );
			ASSERT_TRUE( fused ) << fused.error().message;
			EXPECT_EQ( *plain, *fused );
		}

		TEST( Legacy, RejectsUnroundedMadFromSm20 )
		{
			const auto result = decompile( "mad.f32 %f, %f, %f, %f;", "sm_20" );
			ASSERT_FALSE( result );
			EXPECT_EQ( result.error().message,
			    "'mad.f32' without a rounding modifier requires an sm_1x target" );
		}

		TEST( Legacy, RendersShuffleAndVoteWithoutSyncInAsm )
		{
			const auto shuffle
			    = decompile( "shfl.bfly.b32 %r|%p, %s, 1, 31;", "sm_60" );
			ASSERT_TRUE( shuffle ) << shuffle.error().message;
			EXPECT_NE( shuffle->find( "shfl.bfly.b32 %0|kd_p, %2, %3, %4;" ),
			    std::string::npos );
			const auto vote = decompile( "vote.any.pred %p, !%q;", "sm_60" );
			ASSERT_TRUE( vote ) << vote.error().message;
			EXPECT_NE( vote->find( "vote.any.pred kd_d, !kd_p;" ), std::string::npos );
			const auto ballot = decompile( "vote.ballot.b32 %r, %q;", "sm_61" );
			ASSERT_TRUE( ballot ) << ballot.error().message;
			EXPECT_NE( ballot->find( "vote.ballot.b32 %0, kd_p;" ), std::string::npos );
		}

		TEST( Legacy, RejectsShuffleAndVoteWithoutSyncOnSm70FromPtx64 )
		{
			const auto removed = decompile( "vote.all.pred %p, %q;", "sm_70" );
			ASSERT_FALSE( removed );
			EXPECT_EQ( removed.error().message,
			    "'vote' without '.sync' is not supported on sm_70 or newer from PTX "
			    "6.4" );
			EXPECT_TRUE( decompile( "vote.all.pred %p, %q;", "sm_70", "6.3" ) );
			const auto shuffle = decompile( "shfl.up.b32 %r, %s, 1, 0;", "sm_80" );
			ASSERT_FALSE( shuffle );
			EXPECT_EQ( shuffle.error().message,
			    "'shfl' without '.sync' is not supported on sm_70 or newer from PTX "
			    "6.4" );
			const auto old = decompile( "shfl.up.b32 %r, %s, 1, 0;", "sm_20" );
			ASSERT_FALSE( old );
			EXPECT_EQ( old.error().message, "'shfl.up.b32' requires sm_30 or newer" );
		}
	}
}
