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
		    = ".reg .b32 %r<8>; .reg .b16 %h<4>; .reg .b64 %d<2>; .reg .b64 %s;\n";

		std::string module_text( std::string_view body, std::string_view version = "9.5",
		    std::string_view target = "sm_80" )
		{
			return ".version " + std::string( version ) + "\n.target "
			    + std::string( target )
			    + "\n.address_size 64\n.visible .entry kernel()\n{\n"
			    + std::string( registers ) + std::string( body ) + "\n}\n";
		}

		void expect_span( const diagnostic& error, const std::string& text,
		    std::string_view offending, std::string_view message )
		{
			EXPECT_EQ( error.message, message );
			const auto offset
			    = text.find( offending, text.find( "{\n" ) + registers.size() );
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
			    << "missing: " << expected << "\n"
			    << output;
		}
	}

	TEST( SurfaceFamily, LiftsAccessesWithoutPaddingElements )
	{
		const auto kernel = lift_kernel(
		    "suld.b.a2d.v2.b8.clamp {%r0, %h1}, [%s, {%r4, %r5, %r6, %r7}];\n"
		    "sust.b.3d.b16.zero [%s, {%r4, %r5, %r6, %r7}], %r0;" );
		ASSERT_EQ( kernel.statements.size(), 2u );
		const auto& load = std::get<ir::surface_load>( kernel.statements[ 0 ].operation );
		EXPECT_EQ( load.geometry, ir::surface_geometry::array2d );
		EXPECT_EQ( load.clamp, ir::surface_clamp::clamp );
		EXPECT_EQ( load.element, ir::width::b8 );
		EXPECT_EQ( load.count, 2u );
		EXPECT_EQ( load.coordinate_count, 3u );
		EXPECT_FALSE( load.cache );
		const auto& store = std::get<ir::surface_store>( kernel.statements[ 1 ].operation );
		EXPECT_EQ( store.count, 1u );
		EXPECT_FALSE( store.formatted );
		EXPECT_EQ( kernel.expressions[ store.values[ 0 ].index ].type, ir::width::b16 );
	}

	TEST( SurfaceFamily, LiftsCacheOperatorsFormattedStoresAndReductions )
	{
		const auto kernel = lift_kernel(
		    "suld.b.2d.cv.v2.b32.trap {%r0, %r1}, [%s, {%r4, %r5}];\n"
		    "sust.p.3d.v4.b32.zero [%s, {%r4, %r5, %r6, %r7}], {%r0, %r1, %r2, %r3};\n"
		    "sured.p.max.1d.b64.clamp [%s, {%r4}], %d0;" );
		ASSERT_EQ( kernel.statements.size(), 3u );
		const auto& load = std::get<ir::surface_load>( kernel.statements[ 0 ].operation );
		EXPECT_EQ( load.cache, ir::surface_cache::cv );
		const auto& store = std::get<ir::surface_store>( kernel.statements[ 1 ].operation );
		EXPECT_TRUE( store.formatted );
		EXPECT_EQ( store.count, 4u );
		EXPECT_EQ( store.coordinate_count, 3u );
		const auto& reduce
		    = std::get<ir::surface_reduce>( kernel.statements[ 2 ].operation );
		EXPECT_TRUE( reduce.formatted );
		EXPECT_EQ( reduce.operation, ir::surface_reduction::maximum );
		EXPECT_EQ( reduce.type, ir::surface_data::b64 );
		EXPECT_EQ( reduce.clamp, ir::surface_clamp::clamp );
		EXPECT_EQ( reduce.coordinate_count, 1u );
	}

	TEST( SurfaceFamily, RendersCudaSurfaceObjectFunctions )
	{
		expect_contains( emit( "suld.b.a1d.v2.b64.trap {%d0, %d1}, [%s, {%r4, %r5}];" ),
		    "{ const ulonglong2 kd_texel = surf1DLayeredread<ulonglong2>(kd_r14, "
		    "kd_s32(kd_r5), "
		    "kd_s32(kd_r4), cudaBoundaryModeTrap); kd_r12 = kd_texel.x; kd_r13 = "
		    "kd_texel.y; }" );
		expect_contains( emit( "suld.b.1d.b8.zero %r0, [%s, %r4];" ),
		    "surf1Dread<unsigned char>(kd_r14, kd_s32(kd_r4), cudaBoundaryModeZero); kd_r0 "
		    "= kd_texel; }" );
		expect_contains(
		    emit( "sust.b.2d.v4.b8.clamp [%s, {%r4, %r5}], {%r0, %r1, %r2, %r3};" ),
		    "surf2Dwrite<uchar4>(make_uchar4(" );
		expect_contains( emit( "suq.depth.b32 %r0, [%s];" ),
		    "asm volatile(\"suq.depth.b32 %0, [%1];\"" );
	}

	TEST( SurfaceFamily, ChecksIndirectSurfaceQueries )
	{
		const auto check = []( const std::string& name, const std::string& version,
		                       std::string_view previous )
		{
			const auto opcode = "suq." + name + ".b32";
			const auto body = opcode + " %r0, [%s];";
			SCOPED_TRACE( opcode );
			const auto parsed
			    = ptx::parse_module( module_text( body, version, "sm_20" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			expect_lift_error( body, opcode,
			    "'" + opcode + "' requires PTX " + version + " or newer", previous,
			    "sm_20" );
			expect_lift_error( body, opcode, "'" + opcode + "' requires sm_20 or newer",
			    version, "sm_13" );

			const auto output = emit( body );
			expect_contains( output,
			    "asm volatile(\"" + opcode
			        + " %0, [%1];\" : \"=r\"(value) : \"l\"(handle));" );
			expect_contains( output, "kd_r0 = kd_suq_" + name + "(kd_r14);" );
		};
		check( "channel_data_type", "3.1", "3.0" );
		check( "channel_order", "3.1", "3.0" );
		check( "array_size", "4.1", "4.0" );
		check( "memory_layout", "4.2", "4.1" );
	}

	TEST( SurfaceFamily, RendersSpellingsWithoutCudaFunctionAsIdenticalInstruction )
	{
		expect_contains( emit( "suld.b.3d.cg.b16.clamp %h0, [%s, {%r4, %r5, %r6, %r7}];" ),
		    "asm volatile(\"suld.b.3d.cg.b16.clamp %0, [%1, {%2, %3, %4, %4}];\" : "
		    "\"=h\"(kd_r8) : \"l\"(kd_r14), \"r\"(kd_r4), \"r\"(kd_r5), \"r\"(kd_r6) : "
		    "\"memory\")" );
		expect_contains( emit( "sust.b.1d.wt.v2.b8.trap [%s, {%r4}], {%h0, %r1};" ),
		    "asm volatile(\"sust.b.1d.wt.v2.b8.trap [%0, {%1}], {%2, %3};\" : : "
		    "\"l\"(kd_r14), \"r\"(kd_r4), \"h\"(static_cast<std::uint16_t>(" );
		expect_contains( emit( "sust.p.a2d.v2.b32.zero [%s, {%r4, %r5, %r6, %r7}], {%r0, "
		                       "%r1};" ),
		    "asm volatile(\"sust.p.a2d.v2.b32.zero [%0, {%1, %2, %3, %3}], {%4, %5};\" : : "
		    "\"l\"(kd_r14), \"r\"(kd_r4), \"r\"(kd_r5), \"r\"(kd_r6), \"r\"(kd_r0), "
		    "\"r\"(kd_r1) : \"memory\")" );
		expect_contains( emit( "sured.b.min.2d.s64.trap [%s, {%r4, %r5}], %d1;" ),
		    "asm volatile(\"sured.b.min.2d.s64.trap [%0, {%1, %2}], %3;\" : : "
		    "\"l\"(kd_r14), \"r\"(kd_r4), \"r\"(kd_r5), \"l\"(kd_r13) : \"memory\")" );
	}

	TEST( SurfaceFamily, RejectsUnsupportedForms )
	{
		expect_parse_error( "sust.p.1d.wb.b32.trap [%s, {%r4}], %r0;", ".wb",
		    "unsupported modifier '.wb'" );
		expect_parse_error( "suld.b.2d.wt.b32.trap %r0, [%s, {%r4, %r5}];", ".wt",
		    "unsupported modifier '.wt'" );
		expect_parse_error( "suld.b.2d.b32 %r0, [%s, {%r4, %r5}];", "suld.b.2d.b32",
		    "expected clamp mode in 'suld.b.2d.b32'" );
		expect_parse_error( "sured.b.add.a1d.u32.trap [%s, {%r4, %r5}], %r0;", ".a1d",
		    "unsupported modifier '.a1d'" );
		expect_parse_error( "suq.normalized_coords.b32 %r0, [%s];", ".normalized_coords",
		    "unsupported modifier '.normalized_coords'" );
		expect_lift_error( "suq.memory_layout.b64 %d0, [%s];", "suq.memory_layout.b64",
		    "'suq.memory_layout.b64' does not support type .b64" );
		expect_lift_error( "suq.array_size.u32 %r0, [%s];", "suq.array_size.u32",
		    "'suq.array_size.u32' does not support type .u32" );
		expect_lift_error(
		    "suq.channel_order.b32 %h0, [%s];", "%h0", "expected a 32-bit register" );
		expect_lift_error( "suq.channel_data_type.b32 %r0, [%r1];", "%r1",
		    "expected a 64-bit address register" );
		expect_lift_error( "suld.b.2d.v4.b64.trap {%d0, %d1, %d0, %d1}, [%s, {%r4, %r5}];",
		    "suld.b.2d.v4.b64.trap", "'suld.b.2d.v4.b64' does not support type .b64" );
		expect_lift_error( "sust.p.2d.b16.trap [%s, {%r4, %r5}], %h0;",
		    "sust.p.2d.b16.trap", "'sust.p.2d.b16' does not support type .b16" );
		expect_lift_error( "sured.b.and.1d.u32.trap [%s, {%r4}], %r0;",
		    "sured.b.and.1d.u32.trap", "'sured.b.and.1d.u32' does not support type .u32" );
		expect_lift_error( "sured.p.add.1d.b64.trap [%s, {%r4}], %d0;",
		    "sured.p.add.1d.b64.trap", "'sured.p.add.1d.b64' does not support type .b64" );
		expect_lift_error( "sured.b.min.1d.u64.trap [%s, {%r4}], %d0;",
		    "sured.b.min.1d.u64.trap", "'sured.b.min.1d.u64' requires PTX 8.1 or newer",
		    "8.0" );
		expect_lift_error( "suld.b.2d.b32.trap %h0, [%s, {%r4, %r5}];", "%h0",
		    "expected a register of at least 32 bits" );
		expect_lift_error( "sust.b.2d.b16.trap [%s, {%r4, %h1}], %r0;", "%h1",
		    "expected a 32-bit integer or bit-size register" );
	}
}
