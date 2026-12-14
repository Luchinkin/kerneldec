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
		    std::string_view body, std::string_view target )
		{
			const auto text = ".version 9.5\n.target " + std::string( target )
			    + "\n.address_size 64\n.visible .entry kernel()\n{\n"
			      ".reg .b32 %r, %c<5>; .reg .b64 %x, %g; .reg .b16 %h<3>; .reg .b8 "
			      "%z<2>;\n"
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

		TEST( L2Hint, RendersDiscardAsTheIdenticalInstruction )
		{
			const auto global = decompile( "discard.global.L2 [%x], 128;", "sm_80" );
			ASSERT_TRUE( global ) << global.error().message;
			EXPECT_NE( global->find( "asm volatile(\"discard.global.L2 [%0], 128;\"" ),
			    std::string::npos );
			const auto generic = decompile( "discard.L2 [%x], 128;", "sm_80" );
			ASSERT_TRUE( generic ) << generic.error().message;
			EXPECT_NE( generic->find( "asm volatile(\"discard.L2 [%0], 128;\"" ),
			    std::string::npos );
			const auto size = decompile( "discard.global.L2 [%x], 64;", "sm_80" );
			ASSERT_FALSE( size );
			EXPECT_EQ( size.error().message, "discard size must be the integer 128" );
			const auto old = decompile( "discard.global.L2 [%x], 128;", "sm_75" );
			ASSERT_FALSE( old );
			EXPECT_EQ(
			    old.error().message, "'discard.global.L2' requires sm_80 or newer" );
		}

		TEST( L2Hint, AppliesBulkPriorityOnSm107fOnly )
		{
			const auto global = decompile(
			    "applypriority.async.bulk.global.bulk_group.L2::evict_normal [%x], %r;",
			    "sm_107f" );
			ASSERT_TRUE( global ) << global.error().message;
			EXPECT_NE(
			    global->find( "cuda::ptx::applypriority_async_bulk_L2_evict_normal("
			                  "__cvta_global_to_generic(" ),
			    std::string::npos );
			const auto generic = decompile(
			    "applypriority.async.bulk.bulk_group.L2::evict_normal [%x], 48;",
			    "sm_107f" );
			ASSERT_TRUE( generic ) << generic.error().message;
			EXPECT_NE(
			    generic->find( "applypriority.async.bulk.bulk_group.L2::evict_normal "
			                   "[%0], %1;" ),
			    std::string::npos );
			const auto size = decompile(
			    "applypriority.async.bulk.bulk_group.L2::evict_normal [%x], 40;",
			    "sm_107f" );
			ASSERT_FALSE( size );
			EXPECT_EQ( size.error().message,
			    "applypriority.async.bulk size must be a multiple of 16" );
			const auto target = decompile(
			    "applypriority.async.bulk.bulk_group.L2::evict_normal [%x], 48;",
			    "sm_120f" );
			ASSERT_FALSE( target );
			EXPECT_EQ( target.error().message,
			    "'applypriority.async.bulk.bulk_group.L2::evict_normal' requires "
			    "target "
			    "sm_107f" );
		}

		TEST( L2Hint, RendersTensorPriorityWithEachCoordinate )
		{
			const auto tile
			    = decompile( "applypriority.async.bulk.tensor.3d.global.bulk_group."
			                 "tile.L2::evict_normal [%x, {%c0, %c1, %c2}];",
			        "sm_107f" );
			ASSERT_TRUE( tile ) << tile.error().message;
			EXPECT_NE(
			    tile->find( "applypriority.async.bulk.tensor.3d.global.bulk_group.tile."
			                "L2::evict_normal [%0, {%1, %2, %3}];" ),
			    std::string::npos );
			const auto count = decompile( "applypriority.async.bulk.tensor.2d.bulk_"
			                              "group.L2::evict_normal [%x, {%c0}];",
			    "sm_107f" );
			EXPECT_FALSE( count );
		}

		TEST( L2Hint, RendersTensorPriorityLoadModesAndOverrides )
		{
			const auto gather
			    = decompile( "applypriority.async.bulk.tensor.2d.global.bulk_group."
			                 "tile::gather4.L2::evict_normal [%x, {%c0, %c1, %c2, "
			                 "%c3, %c4}];",
			        "sm_107f" );
			ASSERT_TRUE( gather ) << gather.error().message;
			EXPECT_NE( gather->find(
			               "applypriority.async.bulk.tensor.2d.global.bulk_group.tile::"
			               "gather4.L2::evict_normal [%0, {%1, %2, %3, %4, %5}];" ),
			    std::string::npos );
			const auto im2col
			    = decompile( "applypriority.async.bulk.tensor.3d.bulk_group.im2col::"
			                 "w.L2::evict_normal.override::global_address [%x, %g, "
			                 "{%c0, %c1, %c2}], {%h0, %h1};",
			        "sm_107f" );
			ASSERT_TRUE( im2col ) << im2col.error().message;
			EXPECT_NE(
			    im2col->find(
			        "applypriority.async.bulk.tensor.3d.bulk_group.im2col::w.L2::"
			        "evict_normal.override::global_address [%0, %1, {%2, %3, %4}], "
			        "{%5, %6};" ),
			    std::string::npos );
			const auto stride
			    = decompile( "applypriority.async.bulk.tensor.2d.bulk_group.tile.L2::"
			                 "evict_normal.override::global_address.override::global_"
			                 "dim_stride [%x, %g, {%z0, %z1}, {%r}, %h2, {%c0, %c1}];",
			        "sm_107f" );
			ASSERT_TRUE( stride ) << stride.error().message;
			EXPECT_NE( stride->find(
			               ".override::global_dim_stride [%0, %1, {%2, %3}, {%4}, %5, "
			               "{%6, %7}];\" : : \"l\"(" ),
			    std::string::npos )
			    << *stride;
			for ( const std::string_view body :
			    { "applypriority.async.bulk.tensor.3d.bulk_group.tile::gather4.L2::"
			      "evict_normal "
			      "[%x, {%c0, %c1, %c2, %c3, %c4}];",
			        "applypriority.async.bulk.tensor.3d.bulk_group.im2col.L2::evict_"
			        "normal."
			        "override::global_address.override::global_dim_stride [%x, %g, "
			        "{%h0, %h1, "
			        "%h2}, {%r, %r}, %h0, {%c0, %c1, %c2}], {%h1};",
			        "applypriority.async.bulk.tensor.1d.bulk_group.L2::evict_normal."
			        "override::"
			        "global_dim [%x, {%z0}, {%c0}];" } )
			{
				const auto rejected = decompile( body, "sm_107f" );
				ASSERT_FALSE( rejected ) << body;
				EXPECT_TRUE( rejected.error().message.starts_with(
				    "unsupported tensor form of '" ) )
				    << rejected.error().message;
			}
		}
	}
}
