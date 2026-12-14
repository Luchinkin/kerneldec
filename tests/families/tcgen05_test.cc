// Recreated from the PTX ISA 9.5 documentation; not executed on hardware (requires sm_100a, sm_101a/sm_110a, sm_103a, sm_107a or their sm_100f/sm_103f/sm_107f/sm_110f families).
#include <kerneldec/cuda/emit.hh>
#include <kerneldec/ptx/lift.hh>
#include <kerneldec/ptx/module.hh>

#include <gtest/gtest.h>

#include <cstddef>
#include <string>
#include <string_view>
#include <variant>

namespace kerneldec::ptx
{
	namespace
	{
		// Register indices: %r0-%r15 0-15, %rd0-%rd7 16-23, %f0-%f3 24-27, %h 28, %p 29.
		constexpr std::string_view declarations
		    = ".reg .b32 %r<16>; .reg .b64 %rd<8>; .reg .f32 %f<4>; .reg .b16 %h;\n"
		      ".reg .pred %p; .shared .align 8 .b64 bar;\n";

		std::string module_text(
		    std::string_view body, std::string_view target = "sm_100a" )
		{
			return ".version 9.5\n.target " + std::string( target )
			    + "\n.address_size 64\n.visible .entry kernel(.param .u64 ptr) {\n"
			    + std::string( declarations ) + std::string( body ) + "\n}";
		}

		std::size_t offset_of(
		    const std::string& text, std::string_view body, std::string_view offending )
		{
			return text.find( body ) + body.rfind( offending );
		}

		void expect_parse_error(
		    std::string_view body, std::string_view offending, std::string_view message )
		{
			SCOPED_TRACE( body );
			const auto text = module_text( body );
			const auto parsed = parse_module( text );
			ASSERT_FALSE( parsed );
			EXPECT_EQ( parsed.error().message, message );
			EXPECT_EQ( parsed.error().span.offset, offset_of( text, body, offending ) );
			EXPECT_EQ( parsed.error().span.length, offending.size() );
		}

		void expect_lift_error( std::string_view body, std::string_view offending,
		    std::string_view message, std::string_view target = "sm_100a" )
		{
			SCOPED_TRACE( body );
			const auto text = module_text( body, target );
			const auto parsed = parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = lift( *parsed );
			ASSERT_FALSE( lifted );
			EXPECT_EQ( lifted.error().message, message );
			EXPECT_EQ( lifted.error().span.offset, offset_of( text, body, offending ) );
			EXPECT_EQ( lifted.error().span.length, offending.size() );
		}

		std::string emit_body( std::string_view body, std::string_view target = "sm_100a" )
		{
			const auto parsed = parse_module( module_text( body, target ) );
			if ( !parsed )
			{
				ADD_FAILURE() << parsed.error().message << "\n" << body;
				return {};
			}
			const auto lifted = lift( *parsed );
			if ( !lifted )
			{
				ADD_FAILURE() << lifted.error().message << "\n" << body;
				return {};
			}
			const auto output = cuda::emit_cuda( *lifted );
			if ( !output )
			{
				ADD_FAILURE() << output.error().message << "\n" << body;
				return {};
			}
			return *output;
		}

		void expect_contains( std::string_view output, std::string_view expected )
		{
			EXPECT_NE( output.find( expected ), std::string_view::npos )
			    << expected << "\nin:\n"
			    << output;
		}

		TEST( Tcgen05Decode, RecordsQualifiersInAnyOrder )
		{
			const std::string_view body = "tcgen05.shift.down.cta_group::2 [%r0];\n"
			                              "tcgen05.mma.ws.sp.cta_group::1.kind::tf32."
			                              "collector::b1::fill [%r1], "
			                              "[%r2], %rd0, [%r3], %r4, %p, %rd1;";
			const auto parsed = parse_module( module_text( body ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& instructions = parsed->entries.front().instructions;
			ASSERT_EQ( instructions.size(), 2u );
			const auto& shift
			    = std::get<tcgen05_instruction>( instructions[ 0 ].operation );
			EXPECT_EQ( shift.qualifiers.operation, tcgen05_operation::shift );
			EXPECT_EQ( shift.qualifiers.cta_group, 2u );
			EXPECT_TRUE( shift.qualifiers.down );
			const auto& mma
			    = std::get<tcgen05_instruction>( instructions[ 1 ].operation );
			EXPECT_TRUE( mma.qualifiers.weight_stationary );
			EXPECT_TRUE( mma.qualifiers.sparse );
			EXPECT_EQ( mma.qualifiers.kind, tcgen05_kind::tf32 );
			EXPECT_EQ( mma.qualifiers.collector_b, tcgen05_collector::fill );
			EXPECT_EQ( mma.qualifiers.collector_buffer, 1u );
			EXPECT_EQ( mma.layout.size(), 7u );
			EXPECT_EQ( mma.addresses.size(), 3u );
			EXPECT_EQ( mma.scalars.size(), 4u );
		}

		TEST( Tcgen05Decode, RejectsMalformedQualifiers )
		{
			expect_parse_error( "tcgen05.ld.sync.aligned.32x32b.x3.b32 {%r0}, [%r1];",
			    ".x3", "unsupported modifier '.x3'" );
			expect_parse_error(
			    "tcgen05.foo [%r0];", ".foo", "unsupported modifier '.foo'" );
			expect_parse_error(
			    "tcgen05.st.sync.aligned.32x32b.x1.pack::16b.b32 [%r0], {%r1};",
			    ".pack::16b", "unsupported modifier '.pack::16b'" );
			expect_parse_error( "tcgen05.wait::ld.sync.sync.aligned;", ".sync",
			    "unsupported modifier '.sync'" );
			expect_parse_error(
			    "tcgen05.cp.cta_group::1.128x256b.kind::f16 [%r0], %rd0;", ".kind::f16",
			    "unsupported modifier '.kind::f16'" );
		}

		TEST( Tcgen05Lift, ChecksSpellingsOperandsAndTargets )
		{
			expect_lift_error( "tcgen05.cp.cta_group::1.64x128b [%r0], %rd0;",
			    ".cp.cta_group::1.64x128b",
			    "unsupported tcgen05 instruction 'tcgen05.cp.cta_group::1.64x128b'" );
			expect_lift_error( "tcgen05.ld.aligned.32x32b.x1.b32 {%r0}, [%r1];",
			    ".ld.aligned.32x32b.x1.b32",
			    "unsupported tcgen05 instruction 'tcgen05.ld.aligned.32x32b.x1.b32'" );
			expect_lift_error(
			    "tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale [%r0], "
			    "%rd0, %rd1, %r1, [%r2], [%r3], %p;",
			    ".mma.cta_group::1.kind::mxf4nvf4.block_scale",
			    "unsupported tcgen05 instruction "
			    "'tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale'" );
			expect_lift_error( "tcgen05.ld.sync.aligned.16x128b.x1.b32 {%r0}, [%r1];",
			    "{%r0}",
			    "'tcgen05.ld.sync.aligned.16x128b.x1.b32' expects 2 registers" );
			expect_lift_error( "tcgen05.shift.cta_group::1.down [bar];", "bar",
			    "a Tensor Memory address must be a 32-bit register" );
			expect_lift_error( "tcgen05.cp.cta_group::1.128x256b [%r0], %rd0, %rd1;",
			    "[%r0], %rd0, %rd1",
			    "operands do not match 'tcgen05.cp.cta_group::1.128x256b'" );
			expect_lift_error(
			    "tcgen05.ld.sync.aligned.16x32bx2.x1.b32 {%r0}, [%r1], %r2;", "%r2",
			    "'tcgen05.ld.sync.aligned.16x32bx2.x1.b32' requires immHalfSplitoff to "
			    "be an "
			    "integer constant in the range 0..2147483647" );
			expect_lift_error( "tcgen05.shift.cta_group::1.down [%r0];",
			    "tcgen05.shift.cta_group::1.down",
			    "'tcgen05.shift.cta_group::1.down' requires target sm_100a, sm_101a, "
			    "sm_103a, "
			    "sm_107a or sm_110a",
			    "sm_100f" );
			expect_lift_error(
			    "tcgen05.mma.cta_group::1.kind::i8 [%r0], %rd0, %rd1, %r1, %p;",
			    "tcgen05.mma.cta_group::1.kind::i8",
			    "'tcgen05.mma.cta_group::1.kind::i8' requires target sm_100a, sm_101a "
			    "or "
			    "sm_110a",
			    "sm_103a" );
			expect_lift_error( "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale."
			                   "scale_vec::1X [%r0], %rd0, "
			                   "%rd1, %r1, [%r2], [%r3], %p;",
			    "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X",
			    "'tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale.scale_vec::1X' "
			    "requires "
			    "target sm_100a",
			    "sm_103a" );
		}

		TEST( Tcgen05Lift, ChecksPtxVersions )
		{
			const std::string_view body = "tcgen05.alloc.exclusive.cta_group::1.sync."
			                              "aligned.shared::cta.b32 [bar], 96;";
			auto text = module_text( body );
			text.replace( text.find( "9.5" ), 3, "9.3" );
			const auto parsed = parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = lift( *parsed );
			ASSERT_FALSE( lifted );
			EXPECT_EQ( lifted.error().message,
			    "'tcgen05.alloc.exclusive.cta_group::1.sync.aligned.shared::cta.b32' "
			    "requires "
			    "PTX 9.4 or newer" );
			EXPECT_EQ( lifted.error().span.offset, text.find( "tcgen05" ) );
		}

		TEST( Tcgen05Lift, ChecksMmaOperands )
		{
			expect_lift_error(
			    "tcgen05.mma.cta_group::1.kind::f16 [%r0], %rd0, %rd1, %r1, %p, 3;",
			    "[%r0], %rd0, %rd1, %r1, %p, 3",
			    "'tcgen05.mma.cta_group::1.kind::f16' with scale-input-d requires "
			    "target "
			    "sm_100a or sm_100f",
			    "sm_110a" );
			expect_lift_error(
			    "tcgen05.mma.cta_group::1.kind::f16 [%r0], %rd0, %rd1, %r1, %p, 16;",
			    "16",
			    "'tcgen05.mma.cta_group::1.kind::f16' requires scale-input-d to be an "
			    "integer "
			    "constant in the range 0..15" );
			expect_lift_error(
			    "tcgen05.mma.cta_group::1.kind::f8f6f4 [%r0], %rd0, %rd1, %r1, %p, 3;",
			    "[%r0], %rd0, %rd1, %r1, %p, 3",
			    "operands do not match 'tcgen05.mma.cta_group::1.kind::f8f6f4'" );
			expect_lift_error(
			    "tcgen05.mma.cta_group::1.kind::f16.ashift [%r0], %rd0, %rd1, %r1, %p;",
			    "[%r0], %rd0, %rd1, %r1, %p",
			    "'tcgen05.mma.cta_group::1.kind::f16.ashift' requires the A matrix in "
			    "Tensor "
			    "Memory ([a-tmem])" );
			expect_lift_error(
			    "tcgen05.mma.cta_group::2.kind::f16 [%r0], %rd0, %rd1, %r1, "
			    "{%r2, %r3, %r4, %r5}, %p;",
			    "{%r2, %r3, %r4, %r5}",
			    "'tcgen05.mma.cta_group::2.kind::f16' expects 8 registers" );
			expect_lift_error(
			    "tcgen05.mma.cta_group::1.kind::tf32 [%r0], %rd0, %rd1, %r1, 2;", "2",
			    "expected a predicate or the constant 0 or 1" );
			expect_lift_error(
			    "tcgen05.mma.ws.cta_group::1.kind::f16 [%r0], %rd0, %rd1, %r1, "
			    "[%r2], [%r3], %p;",
			    "[%r0], %rd0, %rd1, %r1, [%r2], [%r3], %p",
			    "operands do not match 'tcgen05.mma.ws.cta_group::1.kind::f16'" );
		}

		TEST( Tcgen05Decode, RecordsReductionCompressionAndCollectorBQualifiers )
		{
			const std::string_view body = "tcgen05.ld.red.spcompress.sync.aligned."
			                              "32x32b.x4.f32.b2.min.abs.sp::2:4.NaN "
			                              "{%r0}, {%r1, %r2}, %r3, [%r4];\n"
			                              "tcgen05.mma.cta_group::1.kind::ti16."
			                              "collector::b::use [%r0], %rd0, %rd1, %r1, "
			                              "%p;";
			const auto parsed = parse_module( module_text( body, "sm_107a" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& instructions = parsed->entries.front().instructions;
			ASSERT_EQ( instructions.size(), 2u );
			const auto& load
			    = std::get<tcgen05_instruction>( instructions[ 0 ].operation );
			EXPECT_TRUE( load.qualifiers.reduce );
			EXPECT_TRUE( load.qualifiers.sparse_compress );
			EXPECT_TRUE( load.qualifiers.sparsity_2_4 );
			EXPECT_TRUE( load.qualifiers.index_b2 );
			EXPECT_TRUE( load.qualifiers.absolute );
			EXPECT_TRUE( load.qualifiers.nan );
			EXPECT_EQ( load.qualifiers.reduction, tcgen05_reduction::min );
			EXPECT_EQ( load.qualifiers.element, tcgen05_element::f32 );
			ASSERT_EQ( load.vectors.size(), 2u );
			EXPECT_EQ( load.vectors[ 1 ].registers.size(), 2u );
			const auto& mma
			    = std::get<tcgen05_instruction>( instructions[ 1 ].operation );
			EXPECT_EQ( mma.qualifiers.kind, tcgen05_kind::ti16 );
			EXPECT_EQ( mma.qualifiers.collector_b, tcgen05_collector::use );
			EXPECT_FALSE( mma.qualifiers.collector_b_numbered );
		}

		TEST( Tcgen05Lift, ChecksSm107AndReductionSpellingsAndTargets )
		{
			expect_lift_error(
			    "tcgen05.ld.red.sync.aligned.32x32b.x1.f32.max {%r0}, %r1, [%r2];",
			    ".ld.red.sync.aligned.32x32b.x1.f32.max",
			    "unsupported tcgen05 instruction "
			    "'tcgen05.ld.red.sync.aligned.32x32b.x1.f32.max'",
			    "sm_103f" );
			expect_lift_error( "tcgen05.ld.red.sync.aligned.32x32b.x2.u32.max.abs "
			                   "{%r0, %r1}, %r2, [%r3];",
			    ".ld.red.sync.aligned.32x32b.x2.u32.max.abs",
			    "unsupported tcgen05 instruction "
			    "'tcgen05.ld.red.sync.aligned.32x32b.x2.u32.max.abs'",
			    "sm_103f" );
			expect_lift_error(
			    "tcgen05.ld.red.sync.aligned.32x32b.x2.f32.max {%r0, %r1}, %r2, [%r3];",
			    "tcgen05.ld.red.sync.aligned.32x32b.x2.f32.max",
			    "'tcgen05.ld.red.sync.aligned.32x32b.x2.f32.max' requires target "
			    "sm_101a, "
			    "sm_110a, sm_101f, sm_103f or sm_110f",
			    "sm_100f" );
			expect_lift_error(
			    "tcgen05.ld.spcompress.sync.aligned.32x32b.x4.max.sp::2:4.NaN.f32.b2 "
			    "{%r0}, {%r1, %r2}, [%r3];",
			    ".ld.spcompress.sync.aligned.32x32b.x4.max.sp::2:4.NaN.f32.b2",
			    "unsupported tcgen05 instruction "
			    "'tcgen05.ld.spcompress.sync.aligned.32x32b.x4.max.sp::2:4.NaN.f32.b2'",
			    "sm_107a" );
			expect_lift_error(
			    "tcgen05.ld.spcompress.sync.aligned.32x32b.x4.max.sp::2:4.f32.b2 "
			    "{%r0}, {%r1, %r2}, [%r3];",
			    "tcgen05.ld.spcompress.sync.aligned.32x32b.x4.max.sp::2:4.f32.b2",
			    "'tcgen05.ld.spcompress.sync.aligned.32x32b.x4.max.sp::2:4.f32.b2' "
			    "requires "
			    "target sm_107a",
			    "sm_107f" );
			expect_lift_error(
			    "tcgen05.ld.red.spcompress.sync.aligned.32x32b.x64.max.sp::2:4.f32.b2 "
			    "{%r0}, {%r1}, %r2, [%r3];",
			    "{%r0}",
			    "'tcgen05.ld.red.spcompress.sync.aligned.32x32b.x64.max.sp::2:4.f32.b2'"
			    " expects 2 "
			    "registers",
			    "sm_107a" );
			// The ISA syntax gives .kind::ti16 a collector_b usage and puts collector_b after a
			// collector_a usage or .ashift otherwise; .collector::b::* outside .ws has no buffer.
			for ( const std::string_view spelling :
			    { "tcgen05.mma.cta_group::1.kind::ti16",
			        "tcgen05.mma.cta_group::1.kind::f16.collector::b::use",
			        "tcgen05.mma.cta_group::1.kind::f16.collector::a::fill.collector::"
			        "b0::use" } )
			{
				const auto body
				    = std::string( spelling ) + " [%r0], %rd0, %rd1, %r1, %p;";
				expect_lift_error( body, spelling.substr( 7 ),
				    "unsupported tcgen05 instruction '" + std::string( spelling )
				        + "'",
				    "sm_107f" );
			}
			expect_lift_error( "tcgen05.mma.ws.cta_group::1.kind::f16.collector::b::"
			                   "use [%r0], %rd0, %rd1, %r1, "
			                   "%p;",
			    ".mma.ws.cta_group::1.kind::f16.collector::b::use",
			    "unsupported tcgen05 instruction "
			    "'tcgen05.mma.ws.cta_group::1.kind::f16.collector::b::use'",
			    "sm_107f" );
			expect_lift_error( "tcgen05.mma.cta_group::1.kind::ti16.collector::b::fill "
			                   "[%r0], %rd0, %rd1, %r1, "
			                   "%p;",
			    "tcgen05.mma.cta_group::1.kind::ti16.collector::b::fill",
			    "'tcgen05.mma.cta_group::1.kind::ti16.collector::b::fill' requires "
			    "target "
			    "sm_107f" );
			expect_lift_error(
			    "tcgen05.mma.sp.cta_group::1.kind::mxf4.block_scale.collector::a::"
			    "fill.collector::b::use [%r0], %rd0, %rd1, [%r2], %r1, [%r3], [%r4], "
			    "%p;",
			    "tcgen05.mma.sp.cta_group::1.kind::mxf4.block_scale.collector::a::fill."
			    "collector::b::use",
			    "'tcgen05.mma.sp.cta_group::1.kind::mxf4.block_scale.collector::a::"
			    "fill."
			    "collector::b::use' requires target sm_107a",
			    "sm_107f" );
			// ptxas requires [sp-meta-tmem] even though the sparse .kind::ti16 syntax omits it.
			expect_lift_error(
			    "tcgen05.mma.sp.cta_group::1.kind::ti16.collector::b::fill [%r0], "
			    "%rd0, %rd1, %r1, %p;",
			    "[%r0], %rd0, %rd1, %r1, %p",
			    "operands do not match "
			    "'tcgen05.mma.sp.cta_group::1.kind::ti16.collector::b::fill'",
			    "sm_107f" );
			expect_lift_error(
			    "tcgen05.mma.cta_group::1.kind::f8f6f4.decompress::lut::b [%r0], "
			    "%rd0, %rd1, %r1, %p;",
			    "[%r0], %rd0, %rd1, %r1, %p",
			    "operands do not match "
			    "'tcgen05.mma.cta_group::1.kind::f8f6f4.decompress::lut::b'",
			    "sm_107f" );
			expect_lift_error(
			    "tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster."
			    "multicast::cluster::32b.b64 [bar], %h;",
			    "%h", "expected a 32-bit integer or bit-size register", "sm_107f" );
		}

		TEST( Tcgen05Render, PrefersCudaPtxWrappers )
		{
			const auto output = emit_body(
			    "tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [bar], 64;\n"
			    "tcgen05.dealloc.exclusive.cta_group::1.sync.aligned.b32 %r0, %r1;\n"
			    "tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;\n"
			    "tcgen05.ld.sync.aligned.16x32bx2.x2.pack::16b.b32 {%r0, %f1}, "
			    "[%r2+8], 16;\n"
			    "tcgen05.st.sync.aligned.32x32b.x1.unpack::16b.b32 [%r2], {%r3};\n"
			    "tcgen05.cp.cta_group::2.64x128b.warpx2::01_23.b8x16.b4x16_p64 [%r2], "
			    "%rd1;\n"
			    "tcgen05.shift.down.cta_group::2 [%r2];\n"
			    "@%p tcgen05.wait::st.sync.aligned;\n"
			    "tcgen05.fence::after_thread_sync;\n"
			    "tcgen05.mma.cta_group::1.kind::i8 [%r2], %rd1, %rd2, %r3, %p;\n"
			    "tcgen05.mma.cta_group::2.kind::tf32 [%r2], [%r4], %rd2, %r3, {%r0, "
			    "%r1, %r2, "
			    "%r3, %r4, %r5, %r6, %r7}, %p, 3;\n"
			    "tcgen05.mma.ws.cta_group::1.kind::f8f6f4.collector::b2::use [%r2], "
			    "[%r4], "
			    "%rd2, %r3, 1, %rd3;\n"
			    "tcgen05.mma.sp.cta_group::1.kind::mxf4nvf4.block_scale.block16."
			    "collector::a::"
			    "fill [%r2], %rd1, %rd2, [%r5], %r3, [%r6], [%r7], %p;" );
			expect_contains( output, "#include <cuda/ptx>" );
			expect_contains( output,
			    "cuda::ptx::tcgen05_alloc(cuda::ptx::cta_group_2, "
			    "static_cast<std::uint32_t*>(__cvta_shared_to_generic(" );
			expect_contains( output,
			    "cuda::ptx::tcgen05_dealloc_exclusive(cuda::ptx::cta_group_1, kd_r0, "
			    "kd_r1);" );
			expect_contains( output,
			    "cuda::ptx::tcgen05_relinquish_alloc_permit(cuda::ptx::cta_group_1);" );
			expect_contains( output,
			    "{ std::uint32_t kd_tmem[2]; "
			    "cuda::ptx::tcgen05_ld_16x32bx2_pack_16b(kd_tmem, "
			    "kd_r2 + std::uint32_t{8u}, cuda::ptx::n32_t<16>{}); kd_r0 = "
			    "kd_tmem[0]; kd_r25 "
			    "= kd_tmem[1]; }" );
			expect_contains( output,
			    "{ const std::uint32_t kd_tmem[1]{kd_r3}; "
			    "cuda::ptx::tcgen05_st_32x32b_unpack_16b(kd_r2, kd_tmem); }" );
			expect_contains( output,
			    "cuda::ptx::tcgen05_cp_64x128b_warpx2_01_23_b8x16_b4x16_p64(cuda::ptx::"
			    "cta_"
			    "group_2, kd_r2, kd_r17);" );
			expect_contains( output,
			    "cuda::ptx::tcgen05_shift_down(cuda::ptx::cta_group_2, kd_r2);" );
			expect_contains( output, "if (kd_r29) cuda::ptx::tcgen05_wait_st();" );
			expect_contains( output, "cuda::ptx::tcgen05_fence_after_thread_sync();" );
			expect_contains( output,
			    "cuda::ptx::tcgen05_mma<cuda::ptx::dot_kind::i8, "
			    "cuda::ptx::dot_cta_group::cta_group_1>(cuda::ptx::kind_i8, "
			    "cuda::ptx::cta_group_1, kd_r2, kd_r17, kd_r18, kd_r3, kd_r29);" );
			expect_contains( output,
			    "cuda::ptx::tcgen05_mma_tmem_a(cuda::ptx::kind_tf32, "
			    "cuda::ptx::cta_group_2, "
			    "kd_r2, kd_r4, kd_r18, kd_r3, {kd_r0, kd_r1, kd_r2, kd_r3, kd_r4, "
			    "kd_r5, kd_r6, "
			    "kd_r7}, kd_r29, cuda::ptx::n32_t<3>{});" );
			expect_contains( output,
			    "cuda::ptx::tcgen05_mma_ws_tmem_a_collector_b2_use(cuda::ptx::cta_"
			    "group_1, "
			    "cuda::ptx::kind_f8f6f4, kd_r2, kd_r4, kd_r18, kd_r3, true, kd_r19);" );
			expect_contains( output,
			    "cuda::ptx::tcgen05_mma_sp_block_scale_block16_collector_a_fill(cuda::"
			    "ptx::"
			    "kind_mxf4nvf4, cuda::ptx::cta_group_1, kd_r2, kd_r17, kd_r18, kd_r5, "
			    "kd_r3, "
			    "kd_r6, kd_r7, kd_r29);" );
			EXPECT_EQ( output.find( "asm" ), std::string::npos ) << output;
		}

		TEST( Tcgen05Render, SpellsTheIdenticalInstructionInAsmWithoutAWrapper )
		{
			const auto output = emit_body(
			    "tcgen05.alloc.cta_group::1.sync.aligned.b32 [%rd0], %r1;\n"
			    "tcgen05.commit.shared::cluster.cta_group::1.mbarrier::arrive::one."
			    "multicast::cluster.b64 [bar], %h;\n"
			    "tcgen05.mma.cta_group::1.kind::f16.ashift.collector::a::lastuse "
			    "[%r2], [%r4], "
			    "%rd2, %r3, %p;" );
			expect_contains( output,
			    "asm volatile(\"tcgen05.alloc.cta_group::1.sync.aligned.b32 [%0], "
			    "%1;\" : : "
			    "\"l\"(kd_r16), \"r\"(kd_r1) : \"memory\");" );
			expect_contains( output,
			    "asm "
			    "volatile(\"tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::"
			    "cluster.multicast::cluster.b64 [%0], %1;\" : : \"l\"(" );
			expect_contains( output, "\"h\"(kd_r28) : \"memory\");" );
			expect_contains( output,
			    "asm volatile(\"{\\n\\t.reg .pred enable_input_d;\\n\\tsetp.ne.b32 "
			    "enable_input_d, %4, 0;\\n\\ttcgen05.mma.cta_group::1.kind::f16.ashift."
			    "collector::a::lastuse [%0], [%1], %2, %3, enable_input_d;\\n}\" : : "
			    "\"r\"(kd_r2), \"r\"(kd_r4), \"l\"(kd_r18), \"r\"(kd_r3), "
			    "\"r\"(static_cast<std::uint32_t>(kd_r29)) : \"memory\");" );
		}

		TEST( Tcgen05Render, SpellsReductionLoadsWithWrappersAndSm107FormsInAsm )
		{
			const auto output
			    = emit_body( "tcgen05.ld.red.sync.aligned.32x32b.x2.f32.max.abs {%r0, "
			                 "%f1}, %r2, [%r3];\n"
			                 "tcgen05.ld.red.sync.aligned.16x32bx2.x2.min.s32 {%r0, "
			                 "%r1}, %r2, [%r3+4], 16;\n"
			                 "tcgen05.ld.red.sync.aligned.32x32b.x2.f32.max.NaN {%r0, "
			                 "%r1}, %r2, [%r3];\n"
			                 "tcgen05.ld.red.spcompress.sync.aligned.32x32b.x4.min.sp::"
			                 "2:4.f32.b2 {%r4}, "
			                 "{%r5, %r6}, %r7, [%r3];\n"
			                 "tcgen05.ld.spcompress.sync.aligned.32x32b.x4.max.sp::2:4."
			                 "abs.f32.b2 {%r4}, "
			                 "{%r5, %r6}, [%r3];\n"
			                 "tcgen05.mma.cta_group::1.kind::f8f6f4.decompress::lut::b."
			                 "collector::b::use "
			                 "[%r0], [%r2], %rd1, [%r3], %r1, %p;\n"
			                 "tcgen05.commit.cta_group::2.mbarrier::arrive::one.sync_"
			                 "restrict::shared::read::"
			                 "mma::a.multicast::cluster::32b.b64 [%rd2], %r8;",
			        "sm_107a" );
			expect_contains( output,
			    "{ float kd_tmem[2]; const float kd_red = "
			    "cuda::ptx::tcgen05_ld_red_32x32b_abs(cuda::ptx::op_max, kd_tmem, "
			    "kd_r3); kd_r0 = "
			    "__float_as_uint(kd_tmem[0]); kd_r25 = __float_as_uint(kd_tmem[1]); "
			    "kd_r2 = "
			    "__float_as_uint(kd_red); }" );
			expect_contains( output,
			    "{ std::int32_t kd_tmem[2]; const std::int32_t kd_red = "
			    "cuda::ptx::tcgen05_ld_red_16x32bx2(cuda::ptx::op_min, kd_tmem, kd_r3 "
			    "+ "
			    "std::uint32_t{4u}, cuda::ptx::n32_t<16>{}); kd_r0 = "
			    "static_cast<std::uint32_t>(kd_tmem[0]);" );
			expect_contains( output,
			    "asm volatile(\"tcgen05.ld.red.sync.aligned.32x32b.x2.f32.max.NaN {%0, "
			    "%1}, %2, "
			    "[%3];\" : \"=r\"(kd_r0), \"=r\"(kd_r1), \"=r\"(kd_r2) : \"r\"(kd_r3) "
			    ": "
			    "\"memory\");" );
			expect_contains( output,
			    "{ std::uint32_t kd_meta[1]; float kd_tmem[2]; const float kd_red = "
			    "cuda::ptx::tcgen05_ld_red_spcompress_32x32b(cuda::ptx::op_min, "
			    "kd_meta, kd_tmem, "
			    "kd_r3); kd_r4 = kd_meta[0]; kd_r5 = __float_as_uint(kd_tmem[0]);" );
			expect_contains( output,
			    "asm "
			    "volatile(\"tcgen05.ld.spcompress.sync.aligned.32x32b.x4.max.sp::2:4."
			    "abs.f32."
			    "b2 {%0}, {%1, %2}, [%3];\" : \"=r\"(kd_r4), \"=r\"(kd_r5), "
			    "\"=r\"(kd_r6) : "
			    "\"r\"(kd_r3) : \"memory\");" );
			expect_contains( output,
			    "tcgen05.mma.cta_group::1.kind::f8f6f4.decompress::lut::b.collector::b:"
			    ":use [%0], "
			    "[%1], %2, [%3], %4, enable_input_d;" );
			expect_contains( output,
			    "asm "
			    "volatile(\"tcgen05.commit.cta_group::2.mbarrier::arrive::one.sync_"
			    "restrict::"
			    "shared::read::mma::a.multicast::cluster::32b.b64 [%0], %1;\" : : "
			    "\"l\"(kd_r18), "
			    "\"r\"(kd_r8) : \"memory\");" );
		}
	}
}
