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
		constexpr std::string_view header
		    = ".version 9.5\n.target sm_80\n.address_size 64\n";
		constexpr std::string_view registers
		    = ".reg .b32 %a; .reg .b64 %x; .reg .b16 %h; .reg .f32 %f;\n";

		std::string module_text( std::string_view declarations, std::string_view body )
		{
			return std::string( header ) + std::string( declarations )
			    + "\n.visible .entry kernel()\n{\n" + std::string( registers )
			    + std::string( body ) + "\n}\n";
		}

		// The offending token is `token` inside the first `context` found after `from`.
		void expect_span( const diagnostic& error, const std::string& text,
		    std::string_view context, std::string_view token, std::string_view message,
		    std::size_t from )
		{
			EXPECT_EQ( error.message, message ) << text;
			const auto found = text.find( context, from );
			ASSERT_NE( found, std::string::npos );
			EXPECT_EQ( error.span.offset, found + context.find( token ) ) << text;
			EXPECT_EQ( error.span.length, token.size() ) << text;
		}

		void expect_parse_error( std::string_view declarations, std::string_view body,
		    std::string_view context, std::string_view message,
		    std::string_view token = {} )
		{
			const auto text = module_text( declarations, body );
			const auto parsed = ptx::parse_module( text );
			ASSERT_FALSE( parsed ) << text;
			expect_span( parsed.error(), text, context, token.empty() ? context : token,
			    message, header.size() );
		}

		void expect_lift_error( std::string_view declarations, std::string_view body,
		    std::string_view context, std::string_view message,
		    std::string_view token = {} )
		{
			const auto text = module_text( declarations, body );
			const auto parsed = ptx::parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message << "\n" << text;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_FALSE( lifted ) << text;
			expect_span( lifted.error(), text, context, token.empty() ? context : token,
			    message, text.find( "{\n" ) + registers.size() );
		}

		std::string emit( std::string_view declarations, std::string_view body )
		{
			const auto parsed = ptx::parse_module( module_text( declarations, body ) );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			const auto emitted = cuda::emit_cuda( *lifted );
			EXPECT_TRUE( emitted ) << emitted.error().message;
			return *emitted;
		}

		void expect_contains( const std::string& text, std::string_view expected )
		{
			EXPECT_NE( text.find( expected ), std::string::npos )
			    << "missing: " << expected << "\nin:\n"
			    << text;
		}

		TEST( Symbols, ParsesModuleAndEntryVariableDeclarations )
		{
			const auto text
			    = module_text( ".global .align 8 .u32 table[4] = { 1, 2, -1, 0x10 };\n"
			                   ".const .b8 bytes[] = { 1, 2, 3 };\n"
			                   ".visible .global .u64 counter;\n"
			                   ".weak .const .f32 scale = 0.1;\n"
			                   ".extern .shared .align 16 .b8 dynamic[];\n"
			                   ".shared .b32 first, second[2];",
			        ".shared .align 4 .b8 tile[16];\n.local .u32 spill[2];\n"
			        ".param .b32 staged;\nmov.u64 %x, tile;\nret;" );
			const auto parsed = ptx::parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& variables = parsed->variables;
			ASSERT_EQ( variables.size(), 7u );
			EXPECT_EQ( variables[ 0 ].name, "table" );
			EXPECT_EQ( variables[ 0 ].space, ptx::memory_space::global );
			EXPECT_EQ( variables[ 0 ].count, 4u );
			EXPECT_EQ( variables[ 0 ].alignment, 8u );
			EXPECT_EQ( variables[ 0 ].initializer,
			    ( std::vector<std::uint8_t>{
			        1, 0, 0, 0, 2, 0, 0, 0, 255, 255, 255, 255, 16, 0, 0, 0 } ) );
			EXPECT_EQ( variables[ 1 ].space, ptx::memory_space::constant );
			EXPECT_EQ( variables[ 1 ].count, 3u );
			EXPECT_EQ( variables[ 1 ].alignment, 1u );
			EXPECT_EQ( variables[ 2 ].count, 0u );
			EXPECT_TRUE( variables[ 2 ].initializer.empty() );
			EXPECT_EQ( variables[ 3 ].initializer,
			    ( std::vector<std::uint8_t>{ 0xcd, 0xcc, 0xcc, 0x3d } ) );
			EXPECT_TRUE( variables[ 4 ].external );
			EXPECT_EQ( variables[ 4 ].space, ptx::memory_space::shared );
			EXPECT_EQ( variables[ 4 ].count, 0u );
			EXPECT_EQ( variables[ 4 ].alignment, 16u );
			EXPECT_EQ( variables[ 5 ].name, "first" );
			EXPECT_EQ( variables[ 6 ].name, "second" );
			EXPECT_EQ( variables[ 6 ].count, 2u );
			const auto& kernel = parsed->entries.front();
			EXPECT_EQ( kernel.module_variables, 7u );
			ASSERT_EQ( kernel.variables.size(), 3u );
			EXPECT_EQ( kernel.variables[ 0 ].space, ptx::memory_space::shared );
			EXPECT_EQ( kernel.variables[ 1 ].space, ptx::memory_space::local );
			EXPECT_EQ( kernel.variables[ 2 ].space, ptx::memory_space::param );
			const auto& moved
			    = std::get<ptx::move_value>( kernel.instructions[ 0 ].operation );
			EXPECT_EQ(
			    std::get<ptx::symbol_id>( moved.source.value ), ptx::symbol_id{ 7 } );
			EXPECT_EQ( &ptx::symbol_declaration( *parsed, kernel, ptx::symbol_id{ 7 } ),
			    &kernel.variables[ 0 ] );
			EXPECT_EQ( &ptx::symbol_declaration( *parsed, kernel, ptx::symbol_id{ 0 } ),
			    &variables[ 0 ] );
		}

		TEST( Symbols, ScopesBlockDeclarationsAndOnlySeesEarlierModuleVariables )
		{
			const auto reused = ptx::parse_module( module_text( "",
			    "{ .reg .b32 %t; .param .b32 q; mov.b32 %t, 1; }\n"
			    "{ .reg .b32 %t; .param .b32 q; mov.b32 %t, 2; }\n"
			    "{ .reg .b64 %a; mov.b64 %a, 3; }\nmov.b32 %a, 4;\nret;" ) );
			ASSERT_TRUE( reused ) << reused.error().message;
			const auto& kernel = reused->entries.front();
			EXPECT_EQ( kernel.variables.size(), 2u );
			const auto& shadowed
			    = std::get<ptx::move_value>( kernel.instructions[ 3 ].operation );
			EXPECT_EQ( shadowed.destination.id, ptx::register_id{ 0 } );
			expect_parse_error( "", "{ .reg .b32 %t; }\nmov.b32 %t, 1;", "%t, 1",
			    "undefined symbol '%t'", "%t" );
			expect_parse_error( "", "{ .reg .b32 %t; .reg .b32 %t; }", "%t; }",
			    "duplicate symbol '%t'", "%t" );
			const auto later = std::string( header )
			    + ".visible .entry kernel() { .reg .b64 %x; mov.u64 %x, late; ret; }\n"
			      ".global .u32 late;\n";
			const auto parsed = ptx::parse_module( later );
			ASSERT_FALSE( parsed );
			expect_span(
			    parsed.error(), later, "late;", "late", "undefined symbol 'late'", 0 );
		}

		TEST( Symbols, LegacyStorageMustPrecedeItsKernel )
		{
			const std::string prefix = ".version 2.3\n.target sm_20\n.address_size 64\n"
			                           ".visible .entry k() { .reg .u32 %x; ";
			const auto reg = prefix + "mov.u32 %x, %t1; ret; } .reg .b32 %t<2>;";
			const auto local = prefix
			    + "ld.local.u32 %x, [scratch]; ret; } "
			      ".local .u32 scratch;";
			const auto missing_reg = ptx::parse_module( reg );
			ASSERT_FALSE( missing_reg );
			expect_span( missing_reg.error(), reg, "%t1", "%t1",
			    "undefined symbol '%t1'", prefix.size() );
			const auto missing_local = ptx::parse_module( local );
			ASSERT_FALSE( missing_local );
			expect_span( missing_local.error(), local, "[scratch]", "scratch",
			    "undefined symbol 'scratch'", prefix.size() );
		}

		TEST( Symbols, EmitsLegacyStorageLikePrivateDeclarationsInEachKernel )
		{
			const std::string prefix
			    = ".version 2.3\n.target sm_20\n.address_size 64\n";
			const std::string storage
			    = ".reg .b32 %t<3>; .local .align 4 .b32 scratch[8];\n";
			const std::string first = ".visible .entry first() {\n";
			const std::string second = ".visible .entry second() {\n";
			const std::string body = ".reg .u32 %i; mov.u32 %i, 2;\n"
			                         "st.local.b32 scratch[%i], 123;\n"
			                         "ld.local.b32 %t2, [scratch+8]; ret; }\n";
			const auto legacy
			    = ptx::parse_module( prefix + storage + first + body + second + body );
			const auto scoped = ptx::parse_module(
			    prefix + first + storage + body + second + storage + body );
			ASSERT_TRUE( legacy ) << legacy.error().message;
			ASSERT_TRUE( scoped ) << scoped.error().message;
			const auto lifted = ptx::lift( *legacy );
			const auto reference = ptx::lift( *scoped );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			ASSERT_TRUE( reference ) << reference.error().message;
			const auto emitted = cuda::emit_cuda( *lifted );
			const auto expected = cuda::emit_cuda( *reference );
			ASSERT_TRUE( emitted ) << emitted.error().message;
			ASSERT_TRUE( expected ) << expected.error().message;
			EXPECT_EQ( *emitted, *expected );
			expect_contains( *emitted, "    alignas(4) std::uint8_t kd_s0[32]{};" );
		}

		TEST( Symbols, RejectsUnsupportedVariableDeclarations )
		{
			expect_parse_error( ".local .u32 x;", "", ".local",
			    "module-scope .local variables are unsupported" );
			expect_parse_error( ".param .u32 x;", "", ".param",
			    "module-scope .param variables are unsupported" );
			expect_parse_error(
			    ".global .u32 x[];", "", "x[]", "array size is required", "x" );
			expect_parse_error( ".extern .shared .b8 d[4];", "", "d[4]",
			    "external .shared variables must be unsized arrays", "d" );
			expect_parse_error( "", ".extern .global .u32 g;", ".extern",
			    "unsupported linkage for this variable" );
			expect_parse_error( ".common .shared .u32 g;", "", ".common",
			    "unsupported linkage for this variable" );
			expect_parse_error( "", ".visible .shared .u32 g;", ".visible .shared",
			    "unsupported instruction or modifiers", ".visible" );
			expect_parse_error( ".shared .u32 s = 1;", "", "=",
			    "initializers are only supported for .global and .const variables" );
			expect_parse_error( "", ".local .u32 s = 1;", "=",
			    "initializers are only supported for .global and .const variables" );
			expect_parse_error( ".global .u8 g = 256;", "", "256",
			    "initializer does not fit in 8 bits" );
			expect_parse_error( ".global .s8 g = -129;", "", "-129",
			    "initializer does not fit in 8 bits" );
			expect_parse_error( ".global .u32 g = table;", "", "table",
			    "address initializers require a .u64 variable" );
			expect_parse_error( ".global .u32 g[2] = { 1, 2, 7 };", "", "7 }",
			    "too many initializer elements", "7" );
			expect_parse_error( ".global .u32 g[2] = { { 1 } };", "", "{ 1 }",
			    "nested initializers are unsupported", "{" );
			expect_parse_error( ".global .align 3 .u32 g;", "", ".align 3",
			    "alignment must be a power of two", "3" );
			expect_parse_error( ".global .align 2 .u32 g;", "", ".align 2",
			    "alignment is smaller than the element size", "2" );
			expect_parse_error( ".global .pred g;", "", ".pred",
			    "predicate variables must be declared in the register state space" );
			expect_parse_error(
			    ".global .u32 g[2][2] = { 1, 2 };", "", "1, 2", "expected '{'", "1" );
			expect_parse_error(
			    ".global .u32 g[0];", "", "[0]", "array size is out of range", "0" );
			expect_parse_error( ".global .u32 dup; .global .u32 dup;", "", "dup;\n",
			    "duplicate symbol 'dup'", "dup" );
			expect_parse_error( ".global .f32 g = 1;", "", "= 1;",
			    "expected a floating-point initializer", "1" );
			expect_parse_error( ".global .u32 g = 1.5;", "", "1.5",
			    "floating-point literal does not match the variable type" );
			expect_parse_error( ".global .f16 g = 1.5;", "", "1.5",
			    "16-bit floating-point variables cannot have initializers" );
			expect_parse_error( ".extern .shared .b8 d[] = { 1 };", "", "=",
			    "external variables cannot have initializers" );
			expect_parse_error( ".tex .u32 t;", "", ".tex",
			    "expected an entry, function, or variable declaration" );
		}

		TEST( Symbols, PreservesWideStorageSizesAndAlignment )
		{
			const auto output
			    = emit( ".global .b128 table[2]; .const .align 32 .b128 scale[2];",
			        ".shared .b128 tile; .local .b128 spill[3];\n"
			        ".reg .b128 %q; ld.const.b128 %q, [scale];\n"
			        "st.shared.b128 [tile], %q; st.local.b128 [spill+32], %q;\n"
			        "st.global.b128 [table+16], %q; ret;" );
			expect_contains( output, "__device__ alignas(16) std::uint8_t table[32];" );
			expect_contains(
			    output, "__constant__ alignas(32) std::uint8_t scale[32];" );
			expect_contains( output, "__shared__ alignas(16) std::uint8_t kd_s0[16];" );
			expect_contains( output, "alignas(16) std::uint8_t kd_s1[48]{};" );
		}

		TEST( Symbols, RejectsWideInitializersAndOutOfRangeStorage )
		{
			for ( const auto declaration :
			    { ".global .b128 data = 0;", ".const .b128 data[2] = {5, 0x1234};",
			        ".global .b128 data[] = {1};",
			        ".const .b128 data[2][2] = {{1, 2}, {3, 4}};" } )
			{
				expect_parse_error(
				    declaration, "", "=", "'.b128' initializers are unsupported" );
			}
			expect_parse_error( ".global .align 8 .b128 data;", "", ".align 8",
			    "alignment is smaller than the element size", "8" );
			expect_parse_error( ".global .b128 data[65536][4096];", "", "4096",
			    "array size is out of range" );
		}

		TEST( Symbols, RequiresPtx83EvenForUnusedWideStorage )
		{
			for ( const auto declaration :
			    { ".global .b128 data[2];\n.visible .entry k() { ret; }",
			        ".visible .entry k() { .local .b128 data; ret; }",
			        ".visible .entry k() { .param .b128 data; ret; }",
			        ".visible .entry k(.param .b128 data) { ret; }",
			        ".extern .func f(.param .b128 data);\n.visible .entry k() { ret; }",
			        ".func (.param .b128 data) f() { ret; }\n.visible .entry k() { "
			        "ret; }" } )
			{
				const auto text = std::string( ".version 8.2\n.target sm_80\n"
				                               ".address_size 64\n" )
				    + declaration;
				const auto parsed = ptx::parse_module( text );
				ASSERT_TRUE( parsed ) << parsed.error().message << text;
				const auto lifted = ptx::lift( *parsed );
				ASSERT_FALSE( lifted ) << text;
				expect_span( lifted.error(), text, "data", "data",
				    "'.b128' storage requires PTX 8.3 or newer", 0 );
			}
		}

		TEST( Symbols, AcceptsVariableAddressesOnlyThroughMovAndRejectsParameterValues )
		{
			constexpr std::string_view table = ".global .u32 table[4];";
			expect_lift_error( table, "add.u64 %x, table, 1;", "table",
			    "variable operands are only supported by mov and cvta" );
			expect_lift_error( table, "mov.f32 %f, table;", "table",
			    "variable addresses require an integer or bit-size type of at least 16 "
			    "bits" );
			expect_lift_error( "", ".param .b32 staged;\nmov.u64 %x, staged;",
			    "%x, staged",
			    "parameter variables can only be accessed with ld.param and st.param",
			    "staged" );
			expect_lift_error( "", ".param .b8 big[16];\nld.param.u64 %x, [big+4];",
			    "big+4",
			    "misaligned access to a .param aggregate (undefined in the ISA)",
			    "big" );
		}

		TEST( Symbols, LowersVariableAddressesInTheirOwnStateSpace )
		{
			const auto output = emit(
			    ".global .align 8 .u32 table[4] = { 1, 2, -1, 0x10 };\n"
			    ".const .b8 _ZL5bytes[] = { 1, 2, 3 };\n"
			    ".extern .shared .align 16 .b8 dynamic[];",
			    ".shared .align 4 .b8 tile[16];\n.local .u32 spill[2];\n"
			    ".global .u16 hidden;\n"
			    "mov.u64 %x, table;\nmov.u64 %x, _ZL5bytes;\nmov.u64 %x, dynamic;\n"
			    "mov.u32 %a, tile;\nmov.u16 %h, spill;\nmov.u64 %x, hidden;\nret;" );
			expect_contains( output,
			    "\n__device__ alignas(2) std::uint8_t kd_s2[2];\n"
			    "__device__ alignas(8) std::uint8_t table[16] = { 1, 0, 0, 0, 2, 0, 0, "
			    "0, "
			    "255, 255, 255, 255, 16, 0, 0, 0 };\n"
			    "__constant__ alignas(1) std::uint8_t kd_g1[3] = { 1, 2, 3 };\n"
			    "extern __shared__ alignas(16) std::uint8_t dynamic[];\n" );
			expect_contains( output,
			    "    __shared__ alignas(4) std::uint8_t kd_s0[16];\n"
			    "    alignas(4) std::uint8_t kd_s1[8]{};\n\n" );
			expect_contains( output,
			    "    kd_r1 = "
			    "static_cast<std::uint64_t>(__cvta_generic_to_global(table));\n"
			    "    kd_r1 = "
			    "static_cast<std::uint64_t>(__cvta_generic_to_constant(kd_g1));\n"
			    "    kd_r1 = "
			    "static_cast<std::uint64_t>(__cvta_generic_to_shared(dynamic));\n"
			    "    kd_r0 = "
			    "static_cast<std::uint32_t>(static_cast<std::uint64_t>(__cvta_"
			    "generic_to_shared(kd_s0)));\n"
			    "    kd_r2 = "
			    "static_cast<std::uint16_t>(static_cast<std::uint64_t>(__cvta_"
			    "generic_to_local(kd_s1)));\n"
			    "    kd_r1 = "
			    "static_cast<std::uint64_t>(__cvta_generic_to_global(kd_s2));\n" );
		}

		TEST( Symbols, EmitsManagedStorageAtTheMinimumVersionAndTarget )
		{
			const auto parsed = ptx::parse_module(
			    ".version 4.0\n.target sm_30\n.address_size 64\n"
			    ".global .attribute(.managed) .u32 shared_data = 0x92345678;\n"
			    ".global .u32 ordinary;\n.visible .entry kernel() {\n"
			    ".reg .b32 %a;\nld.global.u32 %a, [shared_data];\n"
			    "st.global.u32 [ordinary], %a;\nret;\n}\n" );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto emitted = cuda::emit_cuda( *lifted );
			ASSERT_TRUE( emitted ) << emitted.error().message;
			expect_contains( *emitted,
			    "__device__ __managed__ alignas(4) std::uint8_t shared_data[4] "
			    "= { 120, 86, 52, 146 };" );
			expect_contains(
			    *emitted, "__device__ alignas(4) std::uint8_t ordinary[4];" );
		}

		TEST( Symbols, PreservesManagedLinkageStorageAndExternalReferences )
		{
			const auto output = emit(
			    ".visible .global .attribute(.managed) .align 8 .u32 data[] = "
			    "{10,19};\n"
			    ".extern .global .attribute(.managed) .align 16 .u32 sized[4];\n"
			    ".extern .global .attribute(.managed) .align 4 .u32 outside[];\n"
			    ".weak .global .attribute(.managed) .u32 first;\n"
			    ".common .global .attribute(.managed) .u32 second;",
			    "ld.global.u32 %a, [outside+4];\nst.global.u32 [sized], %a;\nret;" );
			expect_contains( output,
			    "__device__ __managed__ alignas(8) std::uint8_t data[8] "
			    "= { 10, 0, 0, 0, 19, 0, 0, 0 };" );
			expect_contains( output,
			    "extern __device__ __managed__ alignas(16) std::uint8_t sized[16];" );
			expect_contains( output,
			    "extern __device__ __managed__ alignas(4) std::uint8_t outside[];" );
			expect_contains( output, "__cvta_generic_to_global(outside)" );
			expect_contains( output, "__cvta_generic_to_global(sized)" );
			// Weak and common are ordinary definitions within this module.
			expect_contains(
			    output, "__device__ __managed__ alignas(4) std::uint8_t first[4];" );
			expect_contains(
			    output, "__device__ __managed__ alignas(4) std::uint8_t second[4];" );
		}

		TEST( Symbols, KeepsManagedBodyStorageDistinctAndRelocatesOrdinaryAddresses )
		{
			const auto output = emit(
			    ".global .u32 words[2];\n.const .u32 fixed;\n"
			    ".func step() { ret; }\n"
			    ".global .attribute(.managed) .u64 pointers[3] = "
			    "{ generic(words)+4, generic(fixed), step };\n"
			    ".visible .entry other() {\n.global .attribute(.managed) .u32 hidden "
			    "= 33;\n.reg .b32 %a;\nld.global.u32 %a, [hidden];\nret;\n}",
			    ".global .attribute(.managed) .u32 hidden = 44;\n"
			    "ld.global.u32 %a, [hidden];\nret;" );
			expect_contains( output,
			    "__device__ __managed__ alignas(8) kd_initializer2 pointers[1] = { { "
			    "reinterpret_cast<const std::uint8_t*>(words) + 4, "
			    "reinterpret_cast<const std::uint8_t*>(fixed), "
			    "reinterpret_cast<const void*>(&kd_f0) } };" );
			expect_contains( output,
			    "__device__ __managed__ alignas(4) std::uint8_t kd_s0[4] "
			    "= { 33, 0, 0, 0 };" );
			expect_contains( output,
			    "__device__ __managed__ alignas(4) std::uint8_t kd_s1[4] "
			    "= { 44, 0, 0, 0 };" );
			expect_contains( output, "__cvta_generic_to_global(kd_s0)" );
			expect_contains( output, "__cvta_generic_to_global(kd_s1)" );
		}

		TEST( Symbols, RejectsUnsupportedManagedDefinitionsAndInitializers )
		{
			const auto reject
			    = []( std::string_view declarations, std::string_view message,
			          std::string_view version = "4.0",
			          std::string_view target = "sm_30" )
			{
				const auto text = ".version " + std::string( version )
				    + "\n.target " + std::string( target ) + "\n.address_size 64\n"
				    + std::string( declarations )
				    + "\n.visible .entry kernel() { ret; }\n";
				SCOPED_TRACE( text );
				const auto parsed = ptx::parse_module( text );
				ASSERT_TRUE( parsed ) << parsed.error().message;
				const auto lifted = ptx::lift( *parsed );
				ASSERT_FALSE( lifted );
				EXPECT_EQ( lifted.error().message, message );
			};
			constexpr std::string_view global
			    = ".global .attribute(.managed) .u32 data;";
			reject( global, "'.managed' requires PTX 4.0 or newer", "3.2" );
			reject( global, "'.managed' requires sm_30 or newer", "4.0", "sm_20" );
			reject( ".const .attribute(.managed) .u32 data;",
			    "'.managed' requires a .global variable" );
			expect_parse_error( ".extern .global .attribute(.managed) .u32 data = 1;",
			    "", "=", "external variables cannot have initializers" );
			expect_parse_error( "", ".extern .global .attribute(.managed) .u32 data;",
			    ".extern", "unsupported linkage for this variable" );
			expect_lift_error( global, "ld.local.u32 %a, [data];", "data",
			    "variable is not in the .local state space" );
			reject( ".extern .global .attribute(.managed) .u32 data[];\n"
			        ".global .attribute(.managed) .u64 ptr = generic(data)+4;",
			    "a .managed variable address in an initializer is unsupported" );
			reject( std::string( global ) + "\n.const .u64 ptr = generic(data);",
			    "a .managed variable address in an initializer is unsupported" );
		}

		TEST( Symbols, SharesOneUnifiedDefinitionAcrossKernelsAndKeepsBodyStorageDistinct )
		{
			const auto parsed = ptx::parse_module(
			    ".version 8.0\n.target sm_90\n.address_size 64\n"
			    ".global .attribute(.unified(0x8000000000000000,0xffffffffffffffff)) "
			    ".align 16 .u32 payload[2] = {77, 0x12345678};\n"
			    ".visible .entry kd_first() {\n"
			    ".reg .b64 %x; .reg .b32 %a;\n"
			    "mov.u64 %x, payload;\nld.global.u32 %a, [%x].unified;\nret;\n}\n"
			    ".visible .entry second() {\n"
			    ".global .attribute(.unified(19,95)) .u32 hidden;\n"
			    ".reg .b32 %a;\nld.global.u32 %a, [payload+4].unified;\n"
			    "ld.global.u32 %a, [hidden].unified;\nret;\n}\n" );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto emitted = cuda::emit_cuda( *lifted );
			ASSERT_TRUE( emitted ) << emitted.error().message;
			const auto& output = *emitted;
			expect_contains(
			    output, "static __device__ __noinline__ std::uint64_t kdx_g0()" );
			expect_contains( output,
			    ".global "
			    ".attribute(.unified(9223372036854775808,18446744073709551615)) "
			    ".align 16 .b8 kdx_g0_data[8] = { 77, 0, 0, 0, 120, 86, 52, 18 }; "
			    "mov.u64 %0, kdx_g0_data;" );
			EXPECT_EQ( output.find( "kdx_g0_data[" ), output.rfind( "kdx_g0_data[" ) );
			expect_contains(
			    output, "static __device__ __noinline__ std::uint64_t kdx_s0()" );
			expect_contains( output,
			    ".global .attribute(.unified(19,95)) .align 4 .b8 kdx_s0_data[4]; "
			    "mov.u64 %0, kdx_s0_data;" );
			EXPECT_EQ( output.find( "payload" ), std::string::npos );
			EXPECT_EQ( output.find( "hidden" ), std::string::npos );
			EXPECT_EQ( output.find( "__cvta_generic_to_global" ), std::string::npos );
			expect_contains( output, "kdx_r0 = kdx_g0();" );
			const auto second = output.find( "second(" );
			ASSERT_NE( second, std::string::npos );
			EXPECT_NE( output.find( "kdx_g0()", second ), std::string::npos );
			EXPECT_NE( output.find( "kdx_s0()", second ), std::string::npos );
			expect_contains( output, "[%1].unified;" );
		}

		TEST( Symbols, RejectsUnsupportedUnifiedDefinitionsAndAccesses )
		{
			const auto reject
			    = []( std::string_view declarations, std::string_view body,
			          std::string_view message, std::string_view version = "8.0",
			          std::string_view target = "sm_90" )
			{
				const auto text = ".version " + std::string( version )
				    + "\n.target " + std::string( target ) + "\n.address_size 64\n"
				    + std::string( declarations ) + "\n.visible .entry kernel() {\n"
				    + std::string( registers ) + std::string( body )
				    + "\nret;\n}\n";
				SCOPED_TRACE( text );
				const auto parsed = ptx::parse_module( text );
				ASSERT_TRUE( parsed ) << parsed.error().message;
				const auto lifted = ptx::lift( *parsed );
				ASSERT_FALSE( lifted );
				expect_contains( lifted.error().message, message );
			};
			constexpr std::string_view global
			    = ".global .attribute(.unified(19,95)) .u32 data;";
			reject( global, "", "PTX 8.0", "7.8" );
			reject( global, "", "sm_90", "8.0", "sm_80" );
			reject( ".const .attribute(.unified(19,95)) .u32 data;", "", "global" );
			for ( const auto linkage :
			    { ".visible ", ".extern ", ".weak ", ".common " } )
			{
				reject(
				    std::string( linkage ) + std::string( global ), "", "private" );
			}
			reject( ".global .u32 data;\n"
			        ".global .attribute(.unified(19,95)) .u64 ptr = generic(data);",
			    "", "initializer" );
			reject( std::string( global ) + "\n.const .u64 ptr = generic(data);", "",
			    "initializer" );
			reject( ".global .attribute(.managed) .u32 data;",
			    "ld.global.u32 %a, [data].unified;", ".unified variable" );
			reject( global, "ld.global.u32 %a, [data];", "unified" );
			reject( global, "st.global.u32 [data], %a;", "unified" );
			reject( global, "atom.global.add.u32 %a, [data], 1;", "unified" );
		}

		TEST( Symbols, ExtendsTheGeneratedPrefixPastPreservedVariableNames )
		{
			const auto output
			    = emit( ".global .u32 kd_table;", "mov.u64 %x, kd_table;\nret;" );
			expect_contains(
			    output, "__device__ alignas(4) std::uint8_t kd_table[4];\n" );
			expect_contains( output,
			    "    kdx_r1 = "
			    "static_cast<std::uint64_t>(__cvta_generic_to_global(kd_table));\n" );
		}
	}
}
