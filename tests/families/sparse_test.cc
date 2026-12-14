#include <kerneldec/cuda/emit.hh>
#include <kerneldec/ptx/lift.hh>
#include <kerneldec/ptx/module.hh>

#include <gtest/gtest.h>

#include <string>
#include <string_view>

namespace kerneldec
{
	namespace
	{
		std::expected<std::string, diagnostic> decompile(
		    std::string_view body, std::string_view target = "sm_107a" )
		{
			const auto text = ".version 9.5\n.target " + std::string( target )
			    + "\n.address_size 64\n.visible .entry kernel()\n{\n.reg .b32 %r<16>;\n"
			    + std::string( body ) + "\n}\n";
			const auto parsed = ptx::parse_module( text );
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

		TEST( Sparse, RendersCompressionAndDecompressionInAsm )
		{
			const auto compress
			    = decompile( "spcompress.b8.b2.sp::2:4.x2 {%r0}, {%r1, %r2}, "
			                 "{%r3, %r4, %r5, %r6}, %r7;" );
			ASSERT_TRUE( compress ) << compress.error().message;
			EXPECT_NE( compress->find( "asm(\"spcompress.b8.b2.sp::2:4.x2 {%0}, {%1, "
			                           "%2}, {%3, %4, %5, %6}, %7;\"" ),
			    std::string::npos );
			const auto decompress
			    = decompile( "spdecompress.b8.b2.sp::2:4.x1 {%r0}, {%r1}, {%r2};" );
			ASSERT_TRUE( decompress ) << decompress.error().message;
			EXPECT_NE( decompress->find(
			               "asm(\"spdecompress.b8.b2.sp::2:4.x1 {%0}, {%1}, {%2};\"" ),
			    std::string::npos );
		}

		TEST( Sparse, RejectsInvalidFactorsVectorSizesAndTargets )
		{
			// .b2 indices cannot address eight targets (PTX ISA 9.7.10.32).
			const auto factor = decompile(
			    "spdecompress.b8.b2.sp::1:8.x1 {%r0, %r1}, {%r2}, {%r3};" );
			ASSERT_FALSE( factor );
			EXPECT_EQ( factor.error().message, "unsupported modifier '.x1'" );
			const auto size = decompile( "spcompress.b8.b2.sp::2:4.x2 {%r0}, {%r1}, "
			                             "{%r3, %r4, %r5, %r6}, %r7;" );
			ASSERT_FALSE( size );
			EXPECT_EQ( size.error().message, "expected 2 registers in the vector" );
			const auto target = decompile(
			    "spdecompress.b8.b2.sp::2:4.x1 {%r0}, {%r1}, {%r2};", "sm_120a" );
			ASSERT_FALSE( target );
			EXPECT_EQ( target.error().message,
			    "'spdecompress.b8.b2.sp::2:4.x1' requires target sm_107a" );
		}
	}
}
