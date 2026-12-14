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

		constexpr std::string_view twice
		    = ".func (.param .b32 result) twice(.param .b32 value)\n{\n"
		      ".reg .b32 %v;\nld.param.b32 %v, [value];\nadd.u32 %v, %v, %v;\n"
		      "st.param.b32 [result], %v;\nret;\n}\n";

		std::string module_text( std::string_view functions, std::string_view body )
		{
			return std::string( header ) + std::string( functions )
			    + "\n.visible .entry kernel()\n{\n"
			      ".reg .b32 %a, %b; .reg .b64 %x; .reg .pred %p;\n"
			    + std::string( body ) + "\n}\n";
		}

		// The offending token is `token` inside the last occurrence of `context`.
		void expect_span( const diagnostic& error, const std::string& text,
		    std::string_view context, std::string_view token, std::string_view message )
		{
			EXPECT_EQ( error.message, message ) << text;
			const auto found = text.rfind( context );
			ASSERT_NE( found, std::string::npos );
			EXPECT_EQ( error.span.offset, found + context.find( token ) ) << text;
			EXPECT_EQ( error.span.length, token.size() ) << text;
		}

		void expect_parse_error( std::string_view functions, std::string_view body,
		    std::string_view context, std::string_view message,
		    std::string_view token = {} )
		{
			const auto text = module_text( functions, body );
			const auto parsed = ptx::parse_module( text );
			ASSERT_FALSE( parsed ) << text;
			expect_span( parsed.error(), text, context, token.empty() ? context : token,
			    message );
		}

		void expect_lift_error( std::string_view functions, std::string_view body,
		    std::string_view context, std::string_view message, std::string_view token = {},
		    std::string_view target = "sm_80" )
		{
			auto text = module_text( functions, body );
			text.replace( text.find( "sm_80" ), 5, target );
			const auto parsed = ptx::parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message << "\n" << text;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_FALSE( lifted ) << text;
			expect_span( lifted.error(), text, context, token.empty() ? context : token,
			    message );
		}

		std::string emit( std::string_view functions, std::string_view body )
		{
			const auto parsed = ptx::parse_module( module_text( functions, body ) );
			EXPECT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			EXPECT_TRUE( lifted ) << lifted.error().message;
			const auto emitted = cuda::emit_cuda( *lifted );
			EXPECT_TRUE( emitted ) << emitted.error().message;
			return *emitted;
		}

		TEST( Calls, ParsesFunctionsAndBraceScopedCallSequences )
		{
			const auto text = module_text( std::string( twice )
			        + ".visible .func pair(.param .align 4 .b8 packed[8], .param .f32 "
			          "scale)\n{\nret;\n}\n",
			    "{\n.reg .b32 temp_param_reg;\n.param .b32 param0;\n"
			    "st.param.b32 [param0+0], %a;\n.param .b32 retval0;\n"
			    "call.uni (retval0), \ntwice, \n(\nparam0\n);\n"
			    "ld.param.b32 %b, [retval0+0];\n}\n"
			    "call pair, (%x, 0f3F800000);\nret;" );
			const auto parsed = ptx::parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			ASSERT_EQ( parsed->entries.size(), 3u );
			const auto& function = parsed->entries[ 0 ];
			EXPECT_EQ( function.kind, ptx::entry_kind::function );
			EXPECT_EQ( function.name, "twice" );
			ASSERT_EQ( function.results.size(), 1u );
			EXPECT_FALSE( function.results[ 0 ].reg );
			ASSERT_EQ( function.variables.size(), 1u );
			EXPECT_EQ( function.variables[ 0 ].space, ptx::memory_space::param );
			ASSERT_EQ( function.parameters.size(), 1u );
			const auto& pair = parsed->entries[ 1 ];
			EXPECT_EQ( pair.parameters[ 0 ].type,
			    ( ptx::scalar_type{ ptx::type_class::bit, 64 } ) );
			EXPECT_EQ( pair.parameters[ 1 ].type,
			    ( ptx::scalar_type{ ptx::type_class::floating_point, 32 } ) );
			const auto& kernel = parsed->entries[ 2 ];
			EXPECT_EQ( kernel.kind, ptx::entry_kind::kernel );
			EXPECT_EQ( kernel.registers.size(), 5u );
			EXPECT_EQ( kernel.variables.size(), 2u );
			const auto& call
			    = std::get<ptx::call>( kernel.instructions[ 1 ].operation );
			EXPECT_TRUE( call.uniform );
			EXPECT_EQ( std::get<ptx::function_id>( call.callee.value ),
			    ptx::function_id{ 0 } );
			EXPECT_FALSE( call.signature );
			ASSERT_EQ( call.results.size(), 1u );
			EXPECT_EQ( std::get<ptx::symbol_id>( call.results[ 0 ].value ),
			    ptx::symbol_id{ 1 } );
			ASSERT_EQ( call.arguments.size(), 1u );
			EXPECT_EQ( std::get<ptx::symbol_id>( call.arguments[ 0 ].value ),
			    ptx::symbol_id{ 0 } );
			EXPECT_EQ( text.substr( call.callee.span.offset, call.callee.span.length ),
			    "twice" );
			const auto& direct
			    = std::get<ptx::call>( kernel.instructions[ 3 ].operation );
			EXPECT_FALSE( direct.uniform );
			EXPECT_TRUE( direct.results.empty() );
			EXPECT_EQ( std::get<ptx::function_id>( direct.callee.value ),
			    ptx::function_id{ 1 } );
			ASSERT_EQ( direct.arguments.size(), 2u );
			EXPECT_TRUE(
			    std::holds_alternative<ptx::immediate>( direct.arguments[ 1 ].value ) );
		}

		TEST( Calls, MergesPrototypesWithLaterDefinitionsAndAllowsRecursion )
		{
			const auto output
			    = emit( ".func (.param .b32 r) later(.param .b32 n);\n"
			            ".func (.param .b32 r) later(.param .b32 n)\n{\n"
			            ".reg .b32 %n; .reg .pred %done;\nld.param.b32 %n, [n];\n"
			            "setp.eq.u32 %done, %n, 0;\n@%done bra finish;\n"
			            "sub.u32 %n, %n, 1;\n"
			            "{ .param .b32 a; .param .b32 b; st.param.b32 [a], %n;\n"
			            "call (b), later, (a);\nld.param.b32 %n, [b]; }\n"
			            "finish:\nst.param.b32 [r], %n;\nret;\n}\n",
			        "call (%a), later, (7);\nret;" );
			EXPECT_NE( output.find(
			               "\n__device__ std::uint32_t kd_f0(std::uint32_t kd_p0);\n" ),
			    std::string::npos )
			    << output;
			EXPECT_NE( output.find( "    kd_r4 = kd_f0(kd_r3);\n" ), std::string::npos )
			    << output;
			EXPECT_NE( output.find( "    kd_r0 = kd_f0(std::uint32_t{7u});\n" ),
			    std::string::npos )
			    << output;
			expect_parse_error( ".func (.param .b32 r) later(.param .b32 n);\n"
			                    ".func (.param .b64 r) later(.param .b32 n) { ret; }\n",
			    "", "later(.param .b32 n) {",
			    "function definition does not match its declaration", "later" );
			expect_parse_error( std::string( twice ) + std::string( twice ), "",
			    "twice(", "duplicate symbol 'twice'", "twice" );
		}

		TEST( Calls, RendersByValueDeviceFunctionsBeforeKernels )
		{
			const auto output = emit( std::string( twice ) + ".func touch() { ret; }\n",
			    "{\n.param .b32 param0;\nst.param.b32 [param0+0], %a;\n.param .b32 "
			    "retval0;\n"
			    "call.uni (retval0), twice, (param0);\n"
			    "ld.param.b32 %b, [retval0+0];\n}\ncall touch;\nret;" );
			EXPECT_EQ( output,
			    "#include <cstdint>\n"
			    "\n"
			    "__device__ std::uint32_t kd_f0(std::uint32_t kd_p0);\n"
			    "__device__ void kd_f1();\n"
			    "\n"
			    "__device__ std::uint32_t kd_f0(std::uint32_t kd_p0)\n"
			    "{\n"
			    "    std::uint32_t kd_r0{};\n"
			    "    std::uint32_t kd_r1{};\n"
			    "\n"
			    "    kd_r0 = kd_p0;\n"
			    "    kd_r0 = kd_r0 + kd_r0;\n"
			    "    kd_r1 = kd_r0;\n"
			    "    return kd_r1;\n"
			    "}\n"
			    "\n"
			    "__device__ void kd_f1()\n"
			    "{\n"
			    "    return;\n"
			    "}\n"
			    "\n"
			    "extern \"C\" __global__ void kernel()\n"
			    "{\n"
			    "    std::uint32_t kd_r0{};\n"
			    "    std::uint32_t kd_r1{};\n"
			    "    std::uint64_t kd_r2{};\n"
			    "    bool kd_r3{};\n"
			    "    std::uint32_t kd_r4{};\n"
			    "    std::uint32_t kd_r5{};\n"
			    "\n"
			    "    kd_r4 = kd_r0;\n"
			    "    kd_r5 = kd_f0(kd_r4);\n"
			    "    kd_r1 = kd_r5;\n"
			    "    kd_f1();\n"
			    "    return;\n"
			    "}\n" );
		}

		TEST( Calls, AppendsAFinalReturnToValueFunctionsThatFallThrough )
		{
			const auto output
			    = emit( ".func (.param .b64 r) wide(.param .b32 v)\n{\n.reg .b32 %v; "
			            ".reg .pred %q;\n"
			            "ld.param.b32 %v, [v];\nsetp.eq.u32 %q, %v, 0;\n@%q ret;\n"
			            "st.param.b32 [r+4], %v;\n}\n",
			        "{ .param .b64 out; call (out), wide, (%a); ld.param.b32 %b, "
			        "[out+4]; }\nret;" );
			EXPECT_NE(
			    output.find( "    if (kd_r1) return kd_r2;\n" ), std::string::npos )
			    << output;
			EXPECT_NE( output.find( "    return kd_r2;\n}\n" ), std::string::npos )
			    << output;
			EXPECT_NE(
			    output.find( "    kd_r2 = (kd_r2 & std::uint64_t{4294967295ull}) | "
			                 "(static_cast<std::uint64_t>(kd_r0) << 32u);\n" ),
			    std::string::npos )
			    << output;
		}

		TEST( Calls, SharesFormalStorageBeforeAndAfterTakingItsAddress )
		{
			const auto parsed = ptx::parse_module( module_text(
			    ".func (.param .b32 result) adjust(.param .b32 value) {\n"
			    ".reg .b64 %src, %dst; .reg .b32 %word; .reg .pred %zero;\n"
			    "ld.param.b32 %word, [value]; setp.eq.u32 %zero, %word, 0;\n"
			    "mov.u64 %src, value; add.u32 %word, %word, 3;\n"
			    "st.local.b32 [%src], %word; ld.param.b32 %word, [value];\n"
			    "st.param.b32 [result], %word; @%zero ret;\n"
			    "mov.u64 %dst, result; ld.local.b32 %word, [%dst];\n"
			    "xor.b32 %word, %word, 17; st.local.b32 [%dst], %word; ret;\n}\n",
			    ".param .b32 arg, out; st.param.b32 [arg], 7;\n"
			    "call (out), adjust, (arg); ld.param.b32 %a, [out]; ret;" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto& callee = lifted->functions.at( 0 );
			EXPECT_TRUE( lifted->kernels.at( 0 ).memory_variables.empty() );
			ASSERT_EQ( callee.memory_variables.size(), 2u );
			ASSERT_EQ( callee.results.size(), 1u );
			for ( const auto& slot : callee.memory_variables )
			{
				EXPECT_EQ( slot.space, ir::address_space::local );
				EXPECT_GE( slot.alignment, 4u );
			}
			const auto& code = callee.statements;
			const auto symbol = [ & ]( ir::expression_id id )
			{
				const auto& address = callee.expressions.at( id.index );
				return std::get<ir::symbol_address>( address.operation ).variable;
			};
			const auto& copy = std::get<ir::store>( code.at( 0 ).operation );
			EXPECT_EQ( copy.space, ir::address_space::local );
			EXPECT_EQ( std::get<ir::parameter_read>(
			               callee.expressions.at( copy.value.index ).operation )
			               .parameter.index,
			    0u );
			const auto input = symbol( copy.address );
			const auto value = [ & ]( std::size_t index ) -> const auto&
			{
				const auto& assign
				    = std::get<ir::assign>( code.at( index ).operation );
				return callee.expressions.at( assign.value.index ).operation;
			};
			EXPECT_EQ( std::get<ir::symbol_address>( value( 3 ) ).variable, input );
			for ( const auto index : { 1u, 6u } )
			{
				const auto& read = std::get<ir::load>( value( index ) );
				EXPECT_EQ( read.space, ir::address_space::local );
				EXPECT_EQ( symbol( read.address ), input );
			}
			const auto& initial = std::get<ir::store>( code.at( 7 ).operation );
			const auto result = symbol( initial.address );
			EXPECT_NE( result, input );
			EXPECT_EQ( initial.space, ir::address_space::local );
			EXPECT_EQ( std::get<ir::symbol_address>( value( 10 ) ).variable, result );
			// Exit 9 precedes the return-address mov; exit 15 follows an indirect overwrite.
			for ( const auto index : { 9u, 15u } )
			{
				const auto& exit = code.at( index );
				ASSERT_TRUE( std::holds_alternative<ir::return_statement>(
				    exit.operation ) );
				EXPECT_EQ( exit.guard.has_value(), index == 9 );
				const auto& collect = code.at( index - 1 );
				ASSERT_EQ( collect.guard.has_value(), exit.guard.has_value() );
				if ( exit.guard )
				{
					EXPECT_EQ(
					    collect.guard->predicate, exit.guard->predicate );
					EXPECT_EQ( collect.guard->negated, exit.guard->negated );
				}
				EXPECT_EQ( std::get<ir::assign>( collect.operation ).destination,
				    callee.results.front() );
				const auto& read = std::get<ir::load>( value( index - 1 ) );
				EXPECT_EQ( read.space, ir::address_space::local );
				EXPECT_EQ( symbol( read.address ), result );
			}
		}

		TEST( Calls, KeepsAddressTakenArraysContiguousAcrossAbiChunks )
		{
			const auto parsed = ptx::parse_module( module_text(
			    ".func (.param .align 4 .b8 result[12]) rotate_words("
			    ".param .align 4 .b8 data[12]) {\n"
			    ".reg .b32 %src, %dst, %x, %y, %z;\n"
			    "mov.u32 %src, data; ld.local.b32 %x, [%src];\n"
			    "ld.local.b32 %y, [%src+4]; ld.local.b32 %z, [%src+8];\n"
			    "st.param.b32 [result], %y; st.param.b32 [result+4], %z;\n"
			    "mov.u32 %dst, result; st.local.b32 [%dst+8], %x; ret;\n}\n",
			    ".param .align 4 .b8 arg[12], out[12];\n"
			    "st.param.b32 [arg], 1; st.param.b32 [arg+4], 2;\n"
			    "st.param.b32 [arg+8], 3; call (out), rotate_words, (arg);\n"
			    "ld.param.b32 %a, [out]; ld.param.b32 %b, [out+4];\n"
			    "ld.param.b32 %a, [out+8]; ret;" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto& callee = lifted->functions.at( 0 );
			ASSERT_EQ( callee.parameters.size(), 2u );
			ASSERT_EQ( callee.results.size(), 2u );
			EXPECT_EQ( callee.parameters[ 0 ].type, ir::width::b64 );
			EXPECT_EQ( callee.parameters[ 1 ].type, ir::width::b32 );
			EXPECT_EQ(
			    callee.variables.at( callee.results[ 0 ].index ), ir::width::b64 );
			EXPECT_EQ(
			    callee.variables.at( callee.results[ 1 ].index ), ir::width::b32 );
			ASSERT_EQ( callee.memory_variables.size(), 2u );
			for ( const auto& slot : callee.memory_variables )
			{
				EXPECT_EQ( slot.space, ir::address_space::local );
				EXPECT_GE( slot.size_bytes, 12u );
				// Both ABI transfers start with a naturally aligned 64-bit chunk.
				EXPECT_GE( slot.alignment, 8u );
			}
			const auto& code = callee.statements;
			const auto& first = std::get<ir::store>( code.at( 0 ).operation );
			const auto& last = std::get<ir::store>( code.at( 1 ).operation );
			const auto& tail = std::get<ir::add>(
			    callee.expressions.at( last.address.index ).operation );
			EXPECT_EQ( tail.left, first.address );
			EXPECT_EQ( std::get<ir::constant>(
			               callee.expressions.at( tail.right.index ).operation )
			               .value,
			    8u );
			EXPECT_EQ( std::get<ir::parameter_read>(
			               callee.expressions.at( last.value.index ).operation )
			               .parameter.index,
			    1u );
			ASSERT_TRUE(
			    std::holds_alternative<ir::return_statement>( code.back().operation ) );
			const auto& collect
			    = std::get<ir::assign>( code.at( code.size() - 2 ).operation );
			EXPECT_EQ( collect.destination, callee.results[ 1 ] );
			const auto& load = std::get<ir::load>(
			    callee.expressions.at( collect.value.index ).operation );
			EXPECT_EQ( load.space, ir::address_space::local );
			const auto& offset = std::get<ir::add>(
			    callee.expressions.at( load.address.index ).operation );
			EXPECT_NE( offset.left, first.address );
			EXPECT_EQ( std::get<ir::constant>(
			               callee.expressions.at( offset.right.index ).operation )
			               .value,
			    8u );
			for ( const bool readable : { false, true } )
			{
				const auto output
				    = cuda::emit_cuda( *lifted, { .readable = readable } );
				ASSERT_TRUE( output ) << output.error().message;
				SCOPED_TRACE( *output );
				EXPECT_TRUE( output->contains( "__cvta_generic_to_local(" ) );
				EXPECT_TRUE( output->contains( "__cvta_local_to_generic(" ) );
				EXPECT_TRUE( output->contains( readable
				        ? "*kd_local<const std::uint64_t>("
				        : "*static_cast<const std::uint64_t*>(" ) );
				EXPECT_TRUE( output->contains( readable
				        ? "*kd_local<const std::uint32_t>("
				        : "*static_cast<const std::uint32_t*>(" ) );
				EXPECT_FALSE( output->contains( "__grid_constant__" ) );
				EXPECT_FALSE( output->contains( "__cvta_generic_to_param(" ) );
			}
		}

		TEST( Calls, DistinguishesFormalAddressesFromCallerSlotsAndDirectAccess )
		{
			const auto function
			    = []( std::string_view version, std::string_view source )
			{
				return ".version " + std::string( version )
				    + "\n.target sm_60\n.address_size 64\n"
				      ".func (.param .b32 result) take(.param .b32 arg) {\n"
				      ".reg .b32 %ptr; st.param.b32 [result], 1; mov.u32 %ptr, "
				    + std::string( source )
				    + "; ret; }\n.visible .entry kernel() { ret; }";
			};
			for ( const auto& text :
			    { function( "5.0", "arg" ), function( "6.0", "result" ) } )
			{
				const auto parsed = ptx::parse_module( text );
				ASSERT_TRUE( parsed ) << parsed.error().message;
				const auto lifted = ptx::lift( *parsed );
				ASSERT_TRUE( lifted ) << lifted.error().message;
			}
			const auto text = function( "5.0", "result" );
			const auto parsed = ptx::parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_FALSE( lifted );
			expect_span( lifted.error(), text, "result;", "result",
			    "return parameter addresses require PTX 6.0 or newer" );
			expect_lift_error( ".func outer(.param .b32 x) { .reg .b64 %ptr; "
			                   ".param .b32 staged; mov.u64 %ptr, staged; ret; }",
			    "ret;", "staged;",
			    "parameter variables can only be accessed with "
			    "ld.param and st.param",
			    "staged" );
			expect_lift_error( ".func poke(.param .b32 x) { .reg .b32 %ptr; "
			                   "mov.u32 %ptr, x; st.param.b32 [x], 1; ret; }",
			    "ret;", "[x]", "input parameters are read-only", "x" );
			expect_lift_error( ".func (.param .b32 y) peek() { .reg .b32 %ptr; "
			                   "mov.u32 %ptr, y; ld.param.b32 %ptr, [y]; ret; }",
			    "ret;", "[y]", "return parameters cannot be read", "y" );
		}

		TEST( Calls, RejectsUnsupportedCallAndFunctionSyntax )
		{
			expect_parse_error( twice, "call (%a), twice, (%b), proto;", "proto",
			    "undefined symbol 'proto'" );
			expect_parse_error( twice, "call (%a), twice, (%b), skip;\nskip: ret;",
			    "skip;", "symbol has the wrong operand kind", "skip" );
			expect_parse_error( "", "proto: .callprototype _ (.param .b32 x);", "x)",
			    "expected '_'", "x" );
			expect_parse_error( "", "proto: .callprototype (.reg .b32 r) _ ();", "r)",
			    "expected '_'", "r" );
			expect_parse_error( "", "targets: .calltargets kernel;", "kernel;",
			    "symbol has the wrong operand kind", "kernel" );
			expect_parse_error(
			    twice, "call.foo twice;", ".foo", "unsupported modifier '.foo'" );
			expect_parse_error(
			    "", "call missing;", "missing", "undefined symbol 'missing'" );
			expect_parse_error( "", "call kernel;", "kernel;",
			    "symbol has the wrong operand kind", "kernel" );
			expect_parse_error( ".extern .func outside() { ret; }\n", "", "outside",
			    "external functions cannot have a body" );
			expect_parse_error( ".func (.param .b32 a, .param .b32 a) two() { ret; }\n",
			    "", "a) two", "duplicate symbol 'a'", "a" );
			expect_parse_error( ".common .func shared_name() { ret; }\n", "", ".common",
			    "unsupported linkage for this function" );
		}

		void expect_abi_rejection( const std::string& text )
		{
			SCOPED_TRACE( text );
			const auto located = [ & ]( const diagnostic& error )
			{
				EXPECT_FALSE( error.message.empty() );
				EXPECT_GT( error.span.length, 0u );
				EXPECT_LT( error.span.offset, text.size() );
				EXPECT_LE( error.span.offset + error.span.length, text.size() );
			};
			const auto parsed = ptx::parse_module( text );
			if ( !parsed )
			{
				located( parsed.error() );
				return;
			}
			const auto lifted = ptx::lift( *parsed );
			ASSERT_FALSE( lifted );
			located( lifted.error() );
		}

		TEST( Calls, KeepsNamedVectorsAsSingleOperandsUntilLowering )
		{
			const auto parsed = ptx::parse_module( module_text(
			    ".func (.reg .v2 .b64 dst) pack(.reg .v4 .b32 src) {\n"
			    "mov.b64 dst.x, {src.z,src.w}; mov.b64 dst.y, {src.x,src.y}; ret; }",
			    ".reg .v4 .b32 %in; .reg .v2 .b64 %out;\n"
			    "proto: .callprototype (.reg .v2 .b64 _) _ (.reg .v4 .b32 _);\n"
			    "call (%out), pack, (%in); mov.u64 %x, pack;\n"
			    "call (%out), %x, (%in), proto; ret;" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& function = parsed->entries.at( 0 );
			const auto& entry = parsed->entries.at( 1 );
			EXPECT_EQ( function.parameters.at( 0 ).lanes, 4u );
			EXPECT_EQ( function.results.at( 0 ).lanes, 2u );
			EXPECT_EQ( entry.prototypes.at( 0 ).parameters.at( 0 ).lanes, 4u );
			EXPECT_EQ( entry.prototypes.at( 0 ).results.at( 0 ).lanes, 2u );
			for ( const auto index : { 0u, 2u } )
			{
				const auto& call = std::get<ptx::call>(
				    entry.instructions.at( index ).operation );
				ASSERT_EQ( call.arguments.size(), 1u );
				ASSERT_EQ( call.results.size(), 1u );
				EXPECT_EQ( call.arguments.front().lanes, 4u );
				EXPECT_EQ( call.results.front().lanes, 2u );
			}
			const auto lifted = ptx::lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto& callee = lifted->functions.at( 0 );
			ASSERT_EQ( callee.parameters.size(), 4u );
			ASSERT_EQ( callee.results.size(), 2u );
			for ( const auto& parameter : callee.parameters )
			{
				EXPECT_EQ( parameter.type, ir::width::b32 );
			}
			for ( const auto result : callee.results )
			{
				EXPECT_EQ( callee.variables.at( result.index ), ir::width::b64 );
			}
			const auto emitted = cuda::emit_cuda( *lifted );
			ASSERT_TRUE( emitted ) << emitted.error().message;
		}

		TEST( Calls, RejectsMismatchedVectorShapesAndUnsupportedRegisterTypes )
		{
			constexpr std::string_view swap
			    = ".func (.reg .v2 .b32 r) swap(.reg .v2 .b32 v) { "
			      "mov.b32 r.x, v.y; mov.b32 r.y, v.x; ret; }";
			for ( const auto body : { ".reg .v2 .b32 %v; call (%v), swap, (%x);",
			          ".reg .v2 .b32 %v; call (%x), swap, (%v);",
			          ".reg .v2 .b32 %v; call (%v), swap, ({%a,%b});",
			          ".reg .v2 .b32 %v; .reg .v4 .b16 %w; call (%v), swap, (%w);",
			          ".reg .v2 .b32 %v; .reg .v2 .b64 %w; call (%w), swap, (%v);",
			          ".reg .v2 .b32 %v; mov.u64 %x, swap; "
			          "proto: .callprototype (.reg .v2 .b32 _) _ (.reg .v2 .b32 _); "
			          "call (%v), %x, (%a), proto;" } )
			{
				expect_abi_rejection( module_text( swap, body ) );
			}
			expect_abi_rejection( module_text( ".func f(.reg .v2 .b32 v);\n"
			                                   ".func f(.reg .b64 v) { ret; }",
			    "ret;" ) );
			expect_abi_rejection(
			    module_text( ".func f(.reg .pred v) { ret; }", "ret;" ) );
			expect_abi_rejection(
			    module_text( ".func (.reg .b128 v) f() { ret; }", "ret;" ) );
		}

		TEST( Calls, BoundsUnsizedFormalAcrossDirectCallsAndAliasesItsLocalCopy )
		{
			const auto parsed = ptx::parse_module( module_text(
			    ".func consume(.param .b32 n, .param .align 4 .b8 bytes[]);\n"
			    ".func consume(.param .b32 n, .param .align 4 .b8 bytes[]) {\n"
			    ".reg .b64 %ptr; .reg .b32 %v; .reg .pred %skip;\n"
			    "ld.param.b32 %v, [n]; setp.ne.u32 %skip, %v, 12; @%skip ret;\n"
			    "mov.u64 %ptr, bytes; ld.local.b32 %v, [%ptr+8]; ret; }",
			    ".param .align 4 .b8 small[4], big[12];\n"
			    "st.param.b32 [big], 1; st.param.b32 [big+4], 2;\n"
			    "st.param.b32 [big+8], 3; call consume, (12, big);\n"
			    "call consume, (0); st.param.b32 [small], 4;\n"
			    "call consume, (4, small); ret;" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& tail = parsed->entries.at( 0 ).parameters.at( 1 );
			EXPECT_TRUE( tail.variadic );
			EXPECT_TRUE( tail.flattened );
			EXPECT_EQ( tail.count, 12u );
			const auto lifted = ptx::lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto& callee = lifted->functions.at( 0 );
			ASSERT_EQ( callee.parameters.size(), 3u );
			ASSERT_EQ( callee.memory_variables.size(), 1u );
			EXPECT_EQ(
			    callee.memory_variables.front().space, ir::address_space::local );
			EXPECT_GE( callee.memory_variables.front().size_bytes, 12u );
			unsigned calls{};
			for ( const auto& statement : lifted->kernels.at( 0 ).statements )
			{
				if ( const auto* call
				    = std::get_if<ir::call>( &statement.operation ) )
				{
					EXPECT_EQ(
					    call->arguments.size(), callee.parameters.size() );
					++calls;
				}
			}
			EXPECT_EQ( calls, 3u );
		}

		TEST( Calls, OmitsUnusedUnsizedFormalWithoutAnAbiSlot )
		{
			const auto parsed = ptx::parse_module( module_text(
			    ".func huge(.param .b8 bytes[]) { ret; }\n", "call huge; ret;" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& tail = parsed->entries.at( 0 ).parameters.at( 0 );
			EXPECT_TRUE( tail.variadic );
			EXPECT_EQ( tail.count, 0u );
			const auto lifted = ptx::lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			EXPECT_TRUE( lifted->functions.at( 0 ).parameters.empty() );
			EXPECT_TRUE( std::get<ir::call>(
			    lifted->kernels.at( 0 ).statements.at( 0 ).operation )
			        .arguments.empty() );
		}

		TEST( Calls, RejectsInvalidUnsizedFormalPlacementAndEscapes )
		{
			for ( const auto declaration :
			    { ".func f(.param .b8 v[], .param .b32 x) { ret; }",
			        ".func f(.param .u8 v[]) { ret; }",
			        ".func (.param .b8 v[]) f() { ret; }",
			        ".visible .entry bad(.param .b8 v[]) { ret; }",
			        ".extern .func f(.param .b8 v[]);" } )
			{
				expect_abi_rejection( module_text( declaration, "ret;" ) );
			}
			expect_abi_rejection(
			    module_text( "", "proto: .callprototype _ (.param .b8 _[]); ret;" ) );
			expect_abi_rejection( module_text(
			    ".func f(.param .b8 v[]) { .reg .b64 %ptr; mov.u64 %ptr, v; ret; }",
			    "call f; ret;" ) );
			expect_abi_rejection(
			    ".version 5.0\n.target sm_60\n.address_size 64\n"
			    ".func f(.param .b8 x[]);\n.visible .entry k() { ret; }" );
			constexpr std::string_view function
			    = ".func f(.param .b32 n, .param .align 4 .b8 v[]) { ret; }";
			for ( const auto body : { "call f;", "call f, (4, %a);",
			          ".param .align 8 .b8 a[8]; st.param.b64 [a], %x; call f, (8, a);",
			          "mov.u64 %x, f;",
			          "targets: .calltargets f; call %x, (0), targets;" } )
			{
				expect_abi_rejection( module_text( function, body ) );
			}
			for ( const auto prefix :
			    { ".version 5.0\n.target sm_60\n", ".version 6.0\n.target sm_20\n" } )
			{
				auto text = module_text( function, "call f, (0); ret;" );
				text.replace( 0, text.find( ".address_size" ), prefix );
				expect_abi_rejection( text );
			}
		}

		TEST( Calls, ScalesConstantFormalIndexesBeforeFlatteningTheDeviceAbi )
		{
			constexpr std::string_view inputs
			    = ".func pick(.param .align 4 .b16 small[2], .param .align 4 .b32 "
			      "big[4]) "
			      "{ .reg .b32 %a; .reg .b16 %h; ";
			const auto definition = [ & ]( std::string_view body )
			{ return std::string( inputs ) + std::string( body ) + " ret; }"; };
			EXPECT_EQ( emit( definition( "ld.param.b16 %h, small[1]; "
			                             "ld.param::func.b32 %a, big[2];" ),
			               "ret;" ),
			    emit( definition( "ld.param.b16 %h, [small+2]; "
			                      "ld.param::func.b32 %a, [big+8];" ),
			        "ret;" ) );
			expect_lift_error( definition( "ld.param.b16 %h, small[2];" ), "ret;",
			    "small[2]", "parameter load is outside the declared parameter",
			    "small" );
			expect_lift_error( definition( "ld.param.b32 %a, big[%a+1];" ), "ret;",
			    "big[%a+1]",
			    "register indexes into device function parameters are unsupported",
			    "%a" );
		}

		TEST( Calls, IndexesKernelParameterArraysInTheEntryWindow )
		{
			const auto module = []( std::string_view index_type )
			{
				return std::string( header )
				    + ".visible .entry kernel(.param .align 8 .u16 p[4]) {\n.reg ."
				    + std::string( index_type )
				    + " %slot; .reg .b16 %a, %b;\n"
				      "ld.param::entry.v2.u16 {%a,%b}, p[%slot+1];\n}\n";
			};
			const auto parsed = ptx::parse_module( module( "s16" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			EXPECT_TRUE( lifted->kernels.front().parameters.front().grid_constant );
			const auto emitted = cuda::emit_cuda( *lifted );
			ASSERT_TRUE( emitted ) << emitted.error().message;
			EXPECT_NE( emitted->find( "__grid_constant__" ), std::string::npos );
			for ( const auto index : { "f32", "pred", "b128" } )
			{
				const auto text = module( index );
				const auto invalid = ptx::parse_module( text );
				ASSERT_TRUE( invalid ) << invalid.error().message;
				const auto failure = ptx::lift( *invalid );
				ASSERT_FALSE( failure );
				expect_span( failure.error(), text, "p[%slot+1]", "%slot",
				    "array indexes must be integer or bit-size registers of at "
				    "most 64 bits" );
			}
			expect_parse_error( "", ".param .b8 slot[8]; ld.param.b32 %a, slot[%b];",
			    "slot[%b]", "register indexes into call parameters are unsupported",
			    "%b" );
			expect_lift_error( "", ".param .b32 arg; ld.param::entry.u32 %a, [arg];",
			    "[arg]", "expected a kernel parameter address", "arg" );
			expect_lift_error( ".func callee(.param .b32 x) { .reg .b32 %a; "
			                   "ld.param::entry.b32 %a, [x]; ret; }",
			    "ret;", "[x]", "expected a kernel parameter address", "x" );
		}

		void expect_wide_store( const ir::kernel& scope, const ir::assign_elements& store,
		    ir::variable_id source )
		{
			ASSERT_EQ( store.count, 2 );
			EXPECT_NE( store.destinations[ 0 ], store.destinations[ 1 ] );
			for ( unsigned lane = 0; lane < 2; ++lane )
			{
				const auto& half = std::get<ir::wide_half>(
				    scope.expressions.at( store.values[ lane ].index ).operation );
				EXPECT_EQ( half.high, lane == 1 );
				EXPECT_EQ( std::get<ir::variable_read>(
				               scope.expressions.at( half.value.index ).operation )
				               .variable,
				    source );
			}
		}

		TEST( Calls, LoadsWideKernelStorageAndTypedVectorArrays )
		{
			const auto parsed = ptx::parse_module(
			    ".version 8.3\n.target sm_80\n.address_size 64\n"
			    ".visible .entry kernel(.param .b128 word, .param .b128 words[2], "
			    ".param .v2 .u32 pairs[4]) {\n"
			    ".reg .b128 %q; .reg .u32 %i, %v;\n"
			    "ld.param.b128 %q, [word]; ld.param::entry.b128 %q, words[1];\n"
			    "ld.param.b128 %q, words[%i]; ld.param.u32 %v, pairs[%i]; ret; }" );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto& kernel = lifted->kernels.at( 0 );
			ASSERT_EQ( kernel.parameters.size(), 3u );
			for ( const auto index : { 0u, 1u, 2u } )
			{
				const auto& parameter = kernel.parameters[ index ];
				EXPECT_EQ( parameter.size_bytes, index == 0 ? 16u : 32u );
				EXPECT_EQ( parameter.alignment, index == 2 ? 8u : 16u );
				EXPECT_TRUE( parameter.grid_constant );
				const auto& load = std::get<ir::vector_load>(
				    kernel.statements.at( index ).operation );
				EXPECT_EQ( load.element, ir::width::b128 );
				EXPECT_EQ( load.hints.entry_qualifier, index == 1 );
			}
			const auto emitted = cuda::emit_cuda( *lifted );
			ASSERT_TRUE( emitted ) << emitted.error().message;
			EXPECT_NE( emitted->find( "ld.param::entry.b128 b128_value," ),
			    std::string::npos );
		}

		TEST( Calls, PassesScalarWideCallSlotsAsTwoHalves )
		{
			const auto parsed = ptx::parse_module( module_text(
			    ".func (.param .b128 result) copy(.param .b128 input) { "
			    ".reg .b64 %lo, %hi; .reg .b128 %q; "
			    "ld.param.v2.b64 {%lo,%hi}, [input]; "
			    "mov.b128 %q, {%lo,%hi}; st.param.b128 [result], %q; ret; }",
			    ".reg .b128 %q; .reg .b64 %lo, %hi; "
			    ".param .b128 arg, out; st.param.b128 [arg], %q; "
			    "call (out), copy, (arg); ld.param.v2.b64 {%lo,%hi}, [out]; ret;" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto& caller = lifted->kernels.at( 0 );
			const auto& callee = lifted->functions.at( 0 );
			const auto& call
			    = std::get<ir::call>( caller.statements.at( 1 ).operation );
			ASSERT_EQ( call.arguments.size(), 2u );
			ASSERT_EQ( call.results.size(), 2u );
			ASSERT_EQ( callee.parameters.size(), 2u );
			ASSERT_EQ( callee.results.size(), 2u );
			for ( const auto lane : { 0u, 1u } )
			{
				EXPECT_EQ( callee.parameters[ lane ].type, ir::width::b64 );
				EXPECT_EQ( caller.variables.at( call.results[ lane ].index ),
				    ir::width::b64 );
			}
			expect_parse_error( ".func f(.reg .b128 arg) { ret; }", "", ".b128",
			    "'.b128' register parameters are unsupported" );
			expect_lift_error( ".func f(.param .b128 arg) { ret; }",
			    ".reg .b128 %q; call f, (%q);", "%q)",
			    "expected a 16-byte .param variable", "%q" );
		}

		TEST( Calls, PassesWideValuesInAlignedPairsOfChunks )
		{
			const auto parsed = ptx::parse_module(
			    module_text( ".func (.param .align 16 .b8 result[16]) tail("
			                 ".param .align 16 .b8 bytes[32]) {\n"
			                 ".reg .b128 %w; .reg .b64 %lo, %hi;\n"
			                 "ld.weak.param::func.v2.b64 {%lo, %hi}, [bytes+16];\n"
			                 "mov.b128 %w, {%lo, %hi};\n"
			                 "st.param.b128 [result], %w;\nret;\n}\n",
			        ".reg .b128 %w, %tail; .reg .b64 %lo, %hi;\n"
			        ".param .align 16 .b8 arg[32]; .param .align 16 .b8 out[16];\n"
			        "st.param.b128 [arg], %w;\n"
			        "st.weak.param::func.b128 [arg+16], %tail;\n"
			        "call (out), tail, (arg);\n"
			        "ld.param.v2.b64 {%lo, %hi}, [out];\nret;" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;

			const auto& caller = lifted->kernels.at( 0 );
			const auto& callee = lifted->functions.at( 0 );
			const auto& call
			    = std::get<ir::call>( caller.statements.at( 2 ).operation );
			ASSERT_EQ( call.arguments.size(), 4u );
			ASSERT_EQ( call.results.size(), 2u );
			ASSERT_EQ( callee.results.size(), 2u );
			for ( unsigned pair = 0; pair < 2; ++pair )
			{
				const auto& store = std::get<ir::assign_elements>(
				    caller.statements.at( pair ).operation );
				const auto& low = std::get<ir::wide_half>(
				    caller.expressions.at( store.values[ 0 ].index ).operation );
				const auto source = std::get<ir::variable_read>(
				    caller.expressions.at( low.value.index ).operation )
				                        .variable;
				EXPECT_EQ( caller.variable_names.at( source.index ),
				    pair == 0 ? "%w" : "%tail" );
				expect_wide_store( caller, store, source );
				for ( unsigned lane = 0; lane < 2; ++lane )
				{
					const auto argument = call.arguments[ 2 * pair + lane ];
					EXPECT_EQ(
					    std::get<ir::variable_read>(
					        caller.expressions.at( argument.index ).operation )
					        .variable,
					    store.destinations[ lane ] );
				}
			}

			const auto& input
			    = std::get<ir::assign_elements>( callee.statements.at( 0 ).operation );
			const auto& move
			    = std::get<ir::assign>( callee.statements.at( 1 ).operation );
			const auto& pack = std::get<ir::wide_pack>(
			    callee.expressions.at( move.value.index ).operation );
			const auto& result
			    = std::get<ir::assign_elements>( callee.statements.at( 2 ).operation );
			expect_wide_store( callee, result, move.destination );
			const auto& output
			    = std::get<ir::assign_elements>( caller.statements.at( 3 ).operation );
			ASSERT_EQ( input.count, 2 );
			ASSERT_EQ( output.count, 2 );
			for ( unsigned lane = 0; lane < 2; ++lane )
			{
				EXPECT_EQ( std::get<ir::parameter_read>(
				               callee.expressions.at( input.values[ lane ].index )
				                   .operation )
				               .parameter.index,
				    2 + lane );
				EXPECT_EQ( std::get<ir::variable_read>(
				               callee.expressions.at( pack.halves[ lane ].index )
				                   .operation )
				               .variable,
				    input.destinations[ lane ] );
				EXPECT_EQ( result.destinations[ lane ], callee.results[ lane ] );
				EXPECT_EQ( std::get<ir::variable_read>(
				               caller.expressions.at( output.values[ lane ].index )
				                   .operation )
				               .variable,
				    call.results[ lane ] );
			}
		}

		TEST( Calls, GuardsWideCalleeAccessesButNotStaging )
		{
			const auto parsed = ptx::parse_module(
			    module_text( ".func (.param .align 16 .b8 result[16]) guarded("
			                 ".param .align 16 .b8 bytes[16]) {\n"
			                 ".reg .b128 %w; .reg .b64 %lo, %hi; .reg .pred %p;\n"
			                 "@%p ld.param.v2.b64 {%lo, %hi}, [bytes];\n"
			                 "mov.b128 %w, {%lo, %hi};\n"
			                 "@!%p st.weak.param::func.b128 [result], %w;\nret;\n}\n",
			        "ret;" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto& callee = lifted->functions.at( 0 );
			const auto& load = callee.statements.at( 0 );
			const auto& move
			    = std::get<ir::assign>( callee.statements.at( 1 ).operation );
			const auto& store = callee.statements.at( 2 );
			ASSERT_TRUE( load.guard );
			ASSERT_TRUE( store.guard );
			EXPECT_FALSE( load.guard->negated );
			EXPECT_TRUE( store.guard->negated );
			EXPECT_EQ( store.guard->predicate, load.guard->predicate );
			expect_wide_store( callee, std::get<ir::assign_elements>( store.operation ),
			    move.destination );
			constexpr std::string_view message = "call argument and result parameters "
			                                     "cannot be accessed by predicated "
			                                     "instructions";
			expect_lift_error( "",
			    ".reg .b128 %w; .param .align 16 .b8 arg[16]; "
			    "@%p st.param.b128 [arg], %w;",
			    "st.param.b128", message );
			expect_lift_error( "",
			    ".reg .b128 %w; .param .align 16 .b8 out[16]; "
			    "@!%p ld.weak.param::func.b128 %w, [out];",
			    "ld.weak.param::func.b128", message );
		}

		TEST( Calls, RejectsWideLoadsFromByValueParameters )
		{
			constexpr std::string_view message
			    = "128-bit loads from by-value call parameters lose the upper half on "
			      "sm_120";
			expect_lift_error( ".func bad(.param .b128 arg) { .reg .b128 %w; "
			                   "ld.param.b128 %w, [arg]; ret; }",
			    "ret;", "[arg]", message, "arg" );
			expect_lift_error( "",
			    ".reg .b128 %w; .param .b128 out; "
			    "ld.param.b128 %w, [out];",
			    "[out]", message, "out" );
			for ( const std::string opcode : { "ld.param.b128", "ld.weak.param.b128",
			          "ld.param::func.b128", "ld.weak.param::func.b128" } )
			{
				SCOPED_TRACE( opcode );
				expect_lift_error( ".func bad(.param .align 16 .b8 bytes[32]) { "
				                   ".reg .b128 %w; "
				        + opcode + " %w, [bytes+16]; ret; }",
				    "ret;", "[bytes+16]", message, "bytes" );
				expect_lift_error( "",
				    ".reg .b128 %w; .param .align 16 .b8 out[16]; " + opcode
				        + " %w, [out];",
				    "[out]", message, "out" );
			}
		}

		TEST( Calls, RejectsInvalidWideParameterAccesses )
		{
			constexpr std::string_view outside
			    = "parameter load is outside the declared parameter";
			constexpr std::string_view misaligned
			    = "misaligned access to a .param aggregate (undefined in the ISA)";
			expect_lift_error( ".func bad(.param .align 16 .b8 v[31]) { .reg .b128 %w; "
			                   "ld.param.b128 %w, [v+16]; ret; }",
			    "ret;", "[v+16]", outside, "v" );
			expect_lift_error( "",
			    ".reg .b128 %w; .param .align 16 .b8 arg[16]; "
			    "st.param.b128 [arg+16], %w;",
			    "[arg+16]", outside, "arg" );
			expect_lift_error( "",
			    ".reg .b128 %w; .param .align 16 .b8 arg[32]; "
			    "st.param::func.b128 [arg+8], %w;",
			    "[arg+8]", misaligned, "arg" );
			expect_lift_error( ".func bad(.param .align 8 .b8 v[16]) { .reg .b128 %w; "
			                   "ld.param.b128 %w, [v]; ret; }",
			    "ret;", "[v]", misaligned, "v" );
			expect_lift_error( ".func bad(.param .align 16 .b8 v[16]) { .reg .b128 %w; "
			                   "st.param::func.b128 [v], %w; ret; }",
			    "ret;", "[v]", "input parameters are read-only", "v" );
			expect_lift_error(
			    ".func (.param .align 16 .b8 r[16]) bad() { .reg .b128 %w; "
			    "ld.param.b128 %w, [r]; ret; }",
			    "ret;", "[r]", "return parameters cannot be read", "r" );
		}

		TEST( Calls, StagesCachedTransfersInArgumentOrderWithTheCallGuard )
		{
			const auto parsed = ptx::parse_module( module_text(
			    ".extern .func (.param .b64 r) mix(.param .b32 x, .param .b64 y);",
			    ".param .b64 second, out; .param .b32 first;\n"
			    "st.param.wt.b64 [second], %x;\n"
			    "st.weak.param::func.cs.f32 [first], %a;\n"
			    "@!%p call.uni (out), mix, (first, second);\n"
			    "ld.weak.param::func.cv.f64 %x, [out]; ret;" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto& caller = lifted->kernels.at( 0 );
			const auto& statement = caller.statements.at( 2 );
			ASSERT_TRUE( statement.guard );
			EXPECT_TRUE( statement.guard->negated );
			const auto& call = std::get<ir::call>( statement.operation );
			ASSERT_TRUE( call.staging );
			EXPECT_TRUE( call.staging->uniform );
			const auto& arguments = call.staging->arguments;
			ASSERT_EQ( arguments.size(), 2u );
			ASSERT_EQ( call.arguments.size(), arguments.size() );
			for ( const auto& argument : arguments )
			{
				EXPECT_FALSE( argument.array );
				EXPECT_EQ( argument.alignment, argument.size_bytes );
				ASSERT_EQ( argument.transfers.size(), 1u );
				EXPECT_EQ( argument.transfers.front().offset, 0u );
				EXPECT_EQ( argument.transfers.front().count, 1 );
			}
			EXPECT_EQ( arguments[ 0 ].size_bytes, 4u );
			const auto& x = arguments[ 0 ].transfers.front();
			EXPECT_EQ( x.bits, ir::width::b32 );
			EXPECT_EQ( x.type, ir::memory_type::floating_point );
			EXPECT_EQ( x.access, ir::memory_access::cache_streaming );
			EXPECT_TRUE( x.explicit_weak );
			EXPECT_TRUE( x.function_qualifier );
			EXPECT_EQ( arguments[ 1 ].size_bytes, 8u );
			const auto& y = arguments[ 1 ].transfers.front();
			EXPECT_EQ( y.bits, ir::width::b64 );
			EXPECT_EQ( y.type, ir::memory_type::bits );
			EXPECT_EQ( y.access, ir::memory_access::write_through );
			EXPECT_FALSE( y.explicit_weak );
			EXPECT_FALSE( y.function_qualifier );
			ASSERT_TRUE( call.staging->result );
			const auto& slot_result = *call.staging->result;
			EXPECT_FALSE( slot_result.array );
			EXPECT_EQ( slot_result.size_bytes, 8u );
			EXPECT_EQ( slot_result.alignment, 8u );
			ASSERT_EQ( slot_result.transfers.size(), 1u );
			const auto& result = slot_result.transfers.front();
			EXPECT_EQ( result.bits, ir::width::b64 );
			EXPECT_EQ( result.type, ir::memory_type::floating_point );
			EXPECT_EQ( result.access, ir::memory_access::cache_volatile );
			EXPECT_TRUE( result.explicit_weak );
			EXPECT_TRUE( result.function_qualifier );

			const auto read = [ & ]( ir::expression_id id )
			{
				return std::get<ir::variable_read>(
				    caller.expressions.at( id.index ).operation )
				    .variable;
			};
			for ( unsigned index = 0; index < 2; ++index )
			{
				const auto& store = caller.statements.at( 1 - index );
				EXPECT_FALSE( store.guard );
				EXPECT_EQ( read( call.arguments[ index ] ),
				    std::get<ir::assign>( store.operation ).destination );
			}
			ASSERT_EQ( call.results.size(), 1u );
			const auto& load = caller.statements.at( 3 );
			EXPECT_FALSE( load.guard );
			EXPECT_EQ( read( std::get<ir::assign>( load.operation ).value ),
			    call.results.front() );

			const auto output = cuda::emit_cuda( *lifted );
			ASSERT_TRUE( output ) << output.error().message;
			SCOPED_TRACE( *output );
			EXPECT_TRUE( output->contains( "if (!" ) );
			EXPECT_TRUE( output->contains( "asm volatile(\"{ " ) );
			EXPECT_TRUE( output->contains(
			    ".callprototype (.param .b64 _) _ (.param .b32 _, .param .b64 _);" ) );
			const auto slot = [ & ]( std::string_view prefix )
			{
				const auto pos = output->find( prefix );
				EXPECT_NE( pos, std::string::npos ) << prefix;
				if ( pos == std::string::npos )
				{
					return std::string{};
				}
				const auto start = pos + prefix.size();
				return output->substr( start, output->find( ']', start ) - start );
			};
			const auto first = slot( "st.weak.param::func.cs.f32 [" );
			const auto second = slot( "st.param.wt.b64 [" );
			const auto out = slot( "ld.weak.param::func.cv.f64 %0, [" );
			EXPECT_NE( first, second );
			EXPECT_TRUE( output->contains( "[" + first + "], %2; st.param.wt.b64 ["
			    + second + "], %3; call.uni (" + out + "), %1, (" + first + ", "
			    + second + ")," ) );
			EXPECT_TRUE( output->contains( "\"=l\"(" ) );
			EXPECT_TRUE(
			    output->contains( "\"l\"(reinterpret_cast<std::uint64_t>(&mix)), "
			                      "\"r\"(" ) );
			EXPECT_TRUE( output->contains( "), \"l\"(" ) );
			EXPECT_TRUE( output->contains( ": \"memory\"" ) );
		}

		TEST( Calls, UsesNaturalTransfersForRegisterAndLiteralArgumentsOnly )
		{
			constexpr std::string_view function
			    = ".func (.param .b32 r) pick(.param .b64 x, .param .b32 y, .param "
			      ".b32 z) "
			      "{ .reg .b32 %v; ld.param.b32 %v, [y]; st.param.b32 [r], %v; ret; }";
			const auto output = emit( function,
			    ".param .b32 arg; st.param.cg.u32 [arg], %a; "
			    "call (%b), pick, (%x, arg, 7); ret;" );
			SCOPED_TRACE( output );
			EXPECT_TRUE(
			    output.contains( ".callprototype (.param .b32 _) _ "
			                     "(.param .b64 _, .param .b32 _, .param .b32 _); "
			                     "st.param.b64 [" ) );
			EXPECT_TRUE( output.contains( "], %2; st.param.cg.u32 [" ) );
			EXPECT_TRUE( output.contains( "], %3; st.param.b32 [" ) );
			EXPECT_TRUE( output.contains( "], %4; call (" ) );
			EXPECT_TRUE( output.contains( "ld.param.b32 %0, [" ) );
			expect_lift_error( function,
			    ".param .b64 missing; .param .b32 arg; st.param.cg.u32 [arg], %a; "
			    "call (%b), pick, (missing, arg, 7);",
			    "[arg]", "cache operators on by-value call parameters are unsupported",
			    "arg" );
		}

		TEST( Calls, DistinguishesVoidDiscardedAndParameterlessCachedCalls )
		{
			const auto parsed = ptx::parse_module( module_text( std::string( twice )
			        + ".func sink(.param .b32 v) { ret; }\n"
			          ".func (.param .b64 r) source() { st.param.b64 [r], 9; ret; }",
			    ".param .b32 a, b; .param .b64 out;\n"
			    "st.param.wb.s32 [a], %a; call sink, (a);\n"
			    "st.param::func.cg.u32 [b], %b; call twice, (b);\n"
			    "call (out), source; ld.param.lu.b64 %x, [out]; ret;" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto& statements = lifted->kernels.at( 0 ).statements;
			const auto& sink = std::get<ir::call>( statements.at( 1 ).operation );
			ASSERT_TRUE( sink.staging );
			EXPECT_FALSE( sink.staging->uniform );
			EXPECT_FALSE( sink.staging->result );
			EXPECT_EQ( sink.staging->arguments.at( 0 ).transfers.at( 0 ).type,
			    ir::memory_type::signed_integer );
			const auto& discard = std::get<ir::call>( statements.at( 3 ).operation );
			EXPECT_TRUE( discard.results.empty() );
			ASSERT_TRUE( discard.staging );
			EXPECT_EQ( discard.staging->arguments.at( 0 ).transfers.at( 0 ).type,
			    ir::memory_type::unsigned_integer );
			ASSERT_TRUE( discard.staging->result );
			const auto& unused = discard.staging->result->transfers;
			ASSERT_EQ( unused.size(), 1u );
			EXPECT_EQ( unused.front().bits, ir::width::b32 );
			EXPECT_EQ( unused.front().access, ir::memory_access::weak );
			const auto& source = std::get<ir::call>( statements.at( 4 ).operation );
			ASSERT_TRUE( source.staging );
			EXPECT_TRUE( source.staging->arguments.empty() );
			ASSERT_TRUE( source.staging->result );
			EXPECT_EQ( source.staging->result->transfers.at( 0 ).access,
			    ir::memory_access::last_use );

			const auto output = cuda::emit_cuda( *lifted );
			ASSERT_TRUE( output ) << output.error().message;
			SCOPED_TRACE( *output );
			EXPECT_TRUE( output->contains( ".callprototype _ (.param .b32 _); "
			                               "st.param.wb.s32 [" ) );
			EXPECT_TRUE( output->contains( "], %1; call %0, (" ) );
			EXPECT_TRUE(
			    output->contains( ".callprototype (.param .b32 _) _ "
			                      "(.param .b32 _); st.param::func.cg.u32 [" ) );
			EXPECT_TRUE( output->contains( "), %0, (" ) );
			EXPECT_FALSE( output->contains( "ld.param.b32" ) );
			EXPECT_TRUE(
			    output->contains( ".callprototype (.param .b64 _) _; call (" ) );
			EXPECT_TRUE( output->contains( "), %1, (), " ) );
			EXPECT_TRUE( output->contains( "ld.param.lu.b64 %0, [" ) );
		}

		TEST( Calls, OrdersMixedScalarPiecesWithoutMovingGuardedCallsOrAssignments )
		{
			const auto parsed = ptx::parse_module( module_text( twice,
			    ".reg .b16 %lo, %hi; .param .b32 arg, out;\n"
			    "st.weak.param::func.cs.b16 [arg+2], %hi;\n"
			    "st.param.wt.b8 [arg], %lo;\n"
			    "st.weak.param::func.u8 [arg+1], %a;\n"
			    "@!%p call.uni (out), twice, (arg);\n"
			    "ld.param::func.cg.b8 %lo, [out+1];\n"
			    "ld.weak.param::func.lu.b16 %hi, [out+2];\n"
			    "ld.param.ca.s8 %b, [out]; ret;" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto& caller = lifted->kernels.front();
			const auto& statement = caller.statements.at( 3 );
			ASSERT_TRUE( statement.guard );
			EXPECT_TRUE( statement.guard->negated );
			const auto& call = std::get<ir::call>( statement.operation );
			ASSERT_TRUE( call.staging );
			EXPECT_TRUE( call.staging->uniform );
			ASSERT_EQ( call.arguments.size(), 1u );
			ASSERT_EQ( call.results.size(), 1u );
			const auto& arg = call.staging->arguments.at( 0 );
			EXPECT_FALSE( arg.array );
			ASSERT_TRUE( call.staging->result );
			const auto& out = *call.staging->result;
			for ( const auto* slot : { &arg, &out } )
			{
				EXPECT_EQ( slot->size_bytes, 4u );
				ASSERT_EQ( slot->transfers.size(), 3u );
				for ( const auto index : { 0u, 1u, 2u } )
				{
					const auto& piece = slot->transfers[ index ];
					EXPECT_EQ( piece.offset, index );
					EXPECT_EQ( piece.count, 1 );
					EXPECT_EQ( piece.bits,
					    index == 2 ? ir::width::b16 : ir::width::b8 );
				}
			}
			EXPECT_EQ( arg.transfers[ 0 ].access, ir::memory_access::write_through );
			EXPECT_EQ( arg.transfers[ 1 ].access, ir::memory_access::weak );
			EXPECT_TRUE( arg.transfers[ 1 ].explicit_weak );
			EXPECT_TRUE( arg.transfers[ 1 ].function_qualifier );
			EXPECT_EQ( arg.transfers[ 2 ].access, ir::memory_access::cache_streaming );
			EXPECT_EQ( out.transfers[ 0 ].type, ir::memory_type::signed_integer );
			EXPECT_EQ( out.transfers[ 1 ].access, ir::memory_access::cache_global );
			EXPECT_EQ( out.transfers[ 2 ].access, ir::memory_access::last_use );
			const auto source = std::get<ir::variable_read>(
			    caller.expressions.at( call.arguments.front().index ).operation );
			for ( const auto index : { 0u, 1u, 2u } )
			{
				const auto& store = caller.statements.at( index );
				EXPECT_FALSE( store.guard );
				EXPECT_EQ( std::get<ir::assign>( store.operation ).destination,
				    source.variable );
				const auto& load = caller.statements.at( index + 4 );
				EXPECT_FALSE( load.guard );
				const auto dest
				    = std::get<ir::assign>( load.operation ).destination;
				EXPECT_EQ( caller.variable_names.at( dest.index ),
				    index == 0       ? "%lo"
				        : index == 1 ? "%hi"
				                     : "%b" );
			}
			const auto output = cuda::emit_cuda( *lifted );
			ASSERT_TRUE( output ) << output.error().message;
			SCOPED_TRACE( *output );
			EXPECT_TRUE( output->contains( "if (!" ) );
			EXPECT_TRUE( output->contains( "call.uni (" ) );
			EXPECT_TRUE( output->contains( "st.param.wt.b8 [" ) );
			EXPECT_TRUE( output->contains( "st.weak.param::func.u8 [" ) );
			EXPECT_TRUE( output->contains( "st.weak.param::func.cs.b16 [" ) );
			EXPECT_TRUE( output->contains( "ld.param.ca.s8 " ) );
			EXPECT_TRUE( output->contains( "ld.param::func.cg.b8 " ) );
			EXPECT_TRUE( output->contains( "ld.weak.param::func.lu.b16 " ) );
		}

		TEST( Calls, PartitionsIndirectScalarSlotsWithVectorsAndHalfwords )
		{
			for ( const auto signature : {
			          "sig: .callprototype (.param .b64 _) _ (.param .b64 _);",
			          "sig: .calltargets echo;",
			      } )
			{
				SCOPED_TRACE( signature );
				const auto parsed = ptx::parse_module( module_text(
				    ".extern .func (.param .b64 r) echo(.param .b64 v);",
				    std::string( signature )
				        + "\n.reg .b16 %h, %k; .reg .b32 %c, %d;\n"
				          ".param .b64 arg, out; mov.u64 %x, echo;\n"
				          "st.param.cg.b16 [arg+6], %k;\n"
				          "st.weak.param::func.cs.v4.b8 [arg], {%a,%b,%c,%d};\n"
				          "st.param.wb.b16 [arg+4], %h;\n"
				          "@%p call (out), %x, (arg), sig;\n"
				          "ld.param.ca.v2.s16 {%a,%b}, [out+4];\n"
				          "ld.weak.param::func.cv.v4.u8 {%a,%b,%c,%d}, [out]; "
				          "ret;" ) );
				ASSERT_TRUE( parsed ) << parsed.error().message;
				const auto lifted = ptx::lift( *parsed );
				ASSERT_TRUE( lifted ) << lifted.error().message;
				const auto& caller = lifted->kernels.front();
				std::size_t call_index = 0;
				while ( call_index < caller.statements.size()
				    && !std::holds_alternative<ir::indirect_call>(
				        caller.statements[ call_index ].operation ) )
				{
					EXPECT_FALSE( caller.statements[ call_index ].guard );
					++call_index;
				}
				ASSERT_LT( call_index, caller.statements.size() );
				const auto& statement = caller.statements[ call_index ];
				ASSERT_TRUE( statement.guard );
				EXPECT_FALSE( statement.guard->negated );
				const auto& call
				    = std::get<ir::indirect_call>( statement.operation );
				ASSERT_TRUE( call.staging );
				EXPECT_FALSE( call.staging->uniform );
				ASSERT_EQ( call.arguments.size(), 1u );
				ASSERT_EQ( call.results.size(), 1u );
				const auto& stores = call.staging->arguments.at( 0 ).transfers;
				ASSERT_EQ( stores.size(), 3u );
				EXPECT_EQ( stores[ 0 ].count, 4 );
				EXPECT_EQ( stores[ 0 ].bits, ir::width::b8 );
				EXPECT_EQ( stores[ 1 ].offset, 4u );
				EXPECT_EQ( stores[ 1 ].access, ir::memory_access::write_back );
				EXPECT_EQ( stores[ 2 ].offset, 6u );
				EXPECT_EQ( stores[ 2 ].access, ir::memory_access::cache_global );
				ASSERT_TRUE( call.staging->result );
				const auto& loads = call.staging->result->transfers;
				ASSERT_EQ( loads.size(), 2u );
				EXPECT_EQ( loads[ 0 ].count, 4 );
				EXPECT_EQ( loads[ 0 ].bits, ir::width::b8 );
				EXPECT_TRUE( loads[ 0 ].explicit_weak );
				EXPECT_TRUE( loads[ 0 ].function_qualifier );
				EXPECT_EQ( loads[ 1 ].offset, 4u );
				EXPECT_EQ( loads[ 1 ].count, 2 );
				EXPECT_EQ( loads[ 1 ].type, ir::memory_type::signed_integer );
				for ( const auto index : { 1u, 2u } )
				{
					const auto& load
					    = caller.statements.at( call_index + index );
					EXPECT_FALSE( load.guard );
					EXPECT_EQ(
					    std::get<ir::assign_elements>( load.operation ).count,
					    index == 1 ? 2 : 4 );
				}
				const auto output = cuda::emit_cuda( *lifted );
				ASSERT_TRUE( output ) << output.error().message;
				SCOPED_TRACE( *output );
				EXPECT_TRUE( output->contains( "st.weak.param::func.cs.v4.b8 [" ) );
				EXPECT_TRUE( output->contains( "ld.param.ca.v2.s16 {" ) );
				EXPECT_TRUE( output->contains( "ld.weak.param::func.cv.v4.u8 {" ) );
			}
		}

		TEST( Calls, StagesWideStoresAndArrayResultsWithUnpaddedByteTails )
		{
			const auto parsed = ptx::parse_module( module_text(
			    ".extern .func (.param .b8 r[11]) extract(.param .align 16 .b8 v[16], "
			    ".param .align 4 .b8 tag[4]);",
			    ".reg .b128 %w; .reg .b16 %t; .param .align 16 .b8 arg[16];\n"
			    ".param .align 4 .b8 tag[4]; .param .b8 out[11];\n"
			    "st.param.wb.b32 [tag], %a;\n"
			    "st.weak.param::func.wt.b128 [arg], %w;\n"
			    "call (out), extract, (arg, tag);\n"
			    "ld.param.cs.u8 %a, [out+10]; ld.param.ca.b8 %t, [out+9];\n"
			    "ld.param::func.lu.s8 %b, [out+8]; ld.param.cg.b8 %t, [out];\n"
			    "ld.param.cg.b8 %t, [out+1]; ld.param.cg.b8 %t, [out+2];\n"
			    "ld.param.cg.b8 %t, [out+3]; ld.param.cg.b8 %t, [out+4];\n"
			    "ld.param.cg.b8 %t, [out+5]; ld.param.cg.b8 %t, [out+6];\n"
			    "ld.param.cg.b8 %t, [out+7]; ret;" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto& caller = lifted->kernels.front();
			const auto& call
			    = std::get<ir::call>( caller.statements.at( 2 ).operation );
			ASSERT_TRUE( call.staging );
			const auto& slots = call.staging->arguments;
			ASSERT_EQ( slots.size(), 2u );
			ASSERT_EQ( call.arguments.size(), 3u );
			EXPECT_TRUE( slots[ 0 ].array );
			EXPECT_EQ( slots[ 0 ].alignment, 16u );
			EXPECT_EQ( slots[ 0 ].transfers.at( 0 ).bits, ir::width::b128 );
			EXPECT_TRUE( slots[ 1 ].array );
			EXPECT_EQ( slots[ 1 ].size_bytes, 4u );
			EXPECT_EQ( slots[ 1 ].transfers.at( 0 ).bits, ir::width::b32 );
			const auto& wide
			    = std::get<ir::assign_elements>( caller.statements.at( 1 ).operation );
			for ( const auto lane : { 0u, 1u } )
			{
				const auto argument = call.arguments[ lane ];
				EXPECT_EQ( std::get<ir::variable_read>(
				               caller.expressions.at( argument.index ).operation )
				               .variable,
				    wide.destinations[ lane ] );
			}
			ASSERT_TRUE( call.staging->result );
			const auto& result = *call.staging->result;
			EXPECT_TRUE( result.array );
			EXPECT_EQ( result.alignment, 1u );
			EXPECT_EQ( result.size_bytes, 11u );
			ASSERT_EQ( result.transfers.size(), 11u );
			EXPECT_EQ( result.transfers[ 8 ].type, ir::memory_type::signed_integer );
			EXPECT_EQ( result.transfers[ 10 ].offset, 10u );
			ASSERT_EQ( call.results.size(), 2u );
			EXPECT_EQ( caller.variables.at( call.results[ 0 ].index ), ir::width::b64 );
			EXPECT_EQ( caller.variables.at( call.results[ 1 ].index ), ir::width::b32 );
			const auto output = cuda::emit_cuda( *lifted );
			ASSERT_TRUE( output ) << output.error().message;
			SCOPED_TRACE( *output );
			EXPECT_TRUE( output->contains( ".param .align 1 .b8 _[11]" ) );
			EXPECT_TRUE( output->contains( ".param .align 16 .b8 _[16], "
			                               ".param .align 4 .b8 _[4]" ) );
			EXPECT_TRUE( output->contains( "mov.b128 " ) );
			EXPECT_TRUE( output->contains( "st.weak.param::func.wt.b128 [" ) );
			EXPECT_TRUE( output->contains( "ld.param::func.lu.s8 " ) );
			EXPECT_TRUE( output->contains( "+10]" ) );
			EXPECT_FALSE( output->contains( "+11]" ) );
		}

		TEST( Calls, RetainsIndirectArrayLayoutsAcrossMixedVectorFragments )
		{
			const auto output = emit( ".extern .func (.param .align 8 .b8 r[8]) "
			                          "mix(.param .align 8 .b8 v[8]);",
			    "sig: .callprototype (.param .align 8 .b8 _[8]) _ "
			    "(.param .align 8 .b8 _[8]); mov.u64 %x, mix;\n"
			    ".param .align 8 .b8 arg[8]; .param .align 8 .b8 out[8];\n"
			    "st.param.wb.b32 [arg+4], %a;\n"
			    "st.weak.param::func.cs.v2.u16 [arg], {%a,%b};\n"
			    "call (out), %x, (arg), sig;\n"
			    "ld.param.ca.b32 %b, [out+4];\n"
			    "ld.param::func.lu.v2.u16 {%a,%b}, [out]; ret;" );
			SCOPED_TRACE( output );
			EXPECT_TRUE( output.contains( ".callprototype (.param .align 8 .b8 _[8]) "
			                              "_ (.param .align 8 .b8 _[8]);" ) );
			EXPECT_TRUE( output.contains( "st.weak.param::func.cs.v2.u16 [" ) );
			EXPECT_TRUE( output.contains( "st.param.wb.b32 [" ) );
			EXPECT_TRUE( output.contains( "ld.param::func.lu.v2.u16 {" ) );
			EXPECT_TRUE( output.contains( "ld.param.ca.b32 " ) );
			EXPECT_TRUE( output.contains( "+4]" ) );
		}

		TEST( Calls, RejectsUnmatchedOrAmbiguousCachedSlots )
		{
			constexpr std::string_view message
			    = "cache operators on by-value call parameters are unsupported";
			for ( const auto body : {
			          "st.param.cg.b32 [arg], %a;",
			          "st.param.cg.b32 [arg], %a; call (out), twice, (%b);",
			          "st.param.cg.b32 [arg], %a; st.param.b32 [arg], %b; "
			          "call (out), twice, (arg);",
			          "st.param.cg.b32 [arg], %a; mov.b32 %b, %a; call (out), twice, "
			          "(arg);",
			          "@%p bra skip; st.param.cg.b32 [arg], %a; skip: call (out), "
			          "twice, (arg);",
			          "st.param.cg.b32 [arg], %a; call (arg), twice, (arg);",
			      } )
			{
				expect_lift_error( twice,
				    std::string( ".param .b32 arg, out; " ) + body,
				    "st.param.cg.b32 [arg]", message, "arg" );
			}
			expect_lift_error( ".func pair(.param .b32 a, .param .b32 b) { ret; }",
			    ".param .b32 arg; st.param.cs.b32 [arg], %a; call pair, (arg, arg);",
			    "[arg]", message, "arg" );
			expect_lift_error( twice,
			    ".param .b32 out; call (out), twice, (%a); st.param.b32 [out], %a; "
			    "ld.param.ca.b32 %b, [out];",
			    "ld.param.ca.b32 %b, [out]", message, "out" );
			expect_lift_error( twice,
			    ".param .b32 out; call (out), twice, (%a); "
			    "reload: ld.param::func.cg.u32 %b, [out];",
			    "[out]", message, "out" );
			expect_lift_error( ".func wide(.param .b64 v) { ret; }",
			    ".param .b64 arg; st.param.cs.b32 [arg+4], %a; call wide, (arg);",
			    "[arg+4]", message, "arg" );
			expect_lift_error( ".func wide(.param .b64 v) { ret; }",
			    ".param .b64 arg; st.param.cs.b32 [arg], %a; call wide, (arg);",
			    "[arg]", message, "arg" );
		}

		TEST( Calls, RejectsOverlapsHolesAndInteriorLabelsInCachedPartitions )
		{
			constexpr std::string_view message
			    = "cache operators on by-value call parameters are unsupported";
			for ( const auto rest : {
			          "st.param.b8 [arg+1], %b; st.param.b8 [arg+3], %a;",
			          "st.param.b8 [arg+3], %a;",
			          "middle: st.param.b16 [arg+2], %b;",
			      } )
			{
				expect_lift_error( twice,
				    std::string( ".param .b32 arg; st.param.cs.b16 [arg], %a; " )
				        + rest + " call twice, (arg);",
				    "st.param.cs.b16 [arg]", message, "arg" );
			}
			for ( const auto rest : {
			          "ld.param.b16 %a, [out+2];",
			          "ld.param.b8 %a, [out];",
			          "middle: ld.param.b16 %a, [out];",
			      } )
			{
				expect_lift_error( twice,
				    std::string( ".param .b32 out; call (out), twice, (%a); "
				                 "ld.param::func.cg.v2.b8 {%a,%b}, [out+2]; " )
				        + rest,
				    "ld.param::func.cg.v2.b8 {%a,%b}, [out+2]", message, "out" );
			}
			expect_lift_error( twice,
			    ".param .b32 arg; st.param.cs.v4.b8 [arg], {%a,%b,%a,%b}; "
			    "st.param.b16 [arg+2], %a; call twice, (arg);",
			    "[arg]", message, "arg" );
			expect_lift_error( "",
			    "sig: .callprototype _ (.param .b32 _); .param .b32 arg; "
			    "st.param.cs.b8 [arg], %a; st.param.b16 [arg+2], %b; "
			    "call %x, (arg), sig;",
			    "[arg]", message, "arg" );
		}

		TEST( Calls, RejectsCachedTransfersWithoutNaturalSlotAndAccessAlignment )
		{
			constexpr std::string_view message
			    = "cache operators on by-value call parameters are unsupported";
			constexpr std::string_view misaligned
			    = "misaligned access to a .param aggregate (undefined in the ISA)";
			expect_lift_error( ".func sink(.param .align 4 .b8 v[8]) { ret; }",
			    ".param .align 4 .b8 arg[8]; st.param.cs.v2.b32 [arg], {%a,%b}; "
			    "call sink, (arg);",
			    "[arg]", message, "arg" );
			expect_lift_error( ".func sink(.param .align 8 .b8 v[8]) { ret; }",
			    ".param .align 4 .b8 arg[8]; st.param.cs.v2.b16 [arg], {%a,%b}; "
			    "st.param.b32 [arg+4], %a; call sink, (arg);",
			    "[arg]", message, "arg" );
			expect_lift_error( ".func sink(.param .align 8 .b8 v[16]) { ret; }",
			    ".reg .b128 %w; .param .align 8 .b8 arg[16]; "
			    "st.param.wb.b128 [arg], %w; call sink, (arg);",
			    "[arg]", misaligned, "arg" );
			expect_lift_error( ".func sink(.param .align 16 .b8 v[32]) { ret; }",
			    ".reg .b128 %w; .param .align 16 .b8 arg[32]; "
			    "st.param.wb.b128 [arg+8], %w; call sink, (arg);",
			    "[arg+8]", misaligned, "arg" );
			expect_lift_error( ".func sink(.param .align 8 .b32 v) { ret; }",
			    ".param .align 8 .b32 arg; st.param.cg.b32 [arg], %a; "
			    "call sink, (arg);",
			    "[arg]", message, "arg" );
		}

		TEST( Calls, PreservesParameterChecksOnCachedCallSequences )
		{
			constexpr std::string_view predicated
			    = "call argument and result parameters cannot be accessed by "
			      "predicated "
			      "instructions";
			expect_lift_error( twice,
			    ".param .b32 arg; @%p st.param.cg.b32 [arg], %a; call twice, (arg);",
			    "st.param.cg.b32", predicated );
			expect_lift_error( twice,
			    ".param .b32 out; call (out), twice, (%a); "
			    "@!%p ld.weak.param::func.cs.b32 %b, [out];",
			    "ld.weak.param::func.cs.b32", predicated );
			expect_lift_error( twice,
			    ".param .b32 out; call (out), twice, (%a); ld.param.lu.b32 %b, "
			    "[out+4];",
			    "[out+4]", "parameter load is outside the declared parameter", "out" );
			expect_lift_error( twice,
			    ".pragma \"enable_smem_spilling\"; .param .b32 arg; "
			    "st.param.cs.b32 [arg], %a; call twice, (arg);",
			    "\"enable_smem_spilling\"",
			    "'enable_smem_spilling' requires whole-program compilation" );
		}

		TEST( Calls, PreservesPredicationAndSpillingRestrictionsOnPartitionedSlots )
		{
			constexpr std::string_view predicated
			    = "call argument and result parameters cannot be accessed by "
			      "predicated instructions";
			expect_lift_error( twice,
			    ".param .b32 arg; @%p st.param.cs.v2.b16 [arg], {%a,%b}; "
			    "call twice, (arg);",
			    "st.param.cs.v2.b16", predicated );
			expect_lift_error( twice,
			    ".param .b32 out; call (out), twice, (%a); "
			    "@!%p ld.param.lu.v2.b16 {%a,%b}, [out];",
			    "ld.param.lu.v2.b16", predicated );
			expect_lift_error( twice,
			    ".pragma \"enable_smem_spilling\"; .param .b32 arg; "
			    "st.param.cs.b16 [arg+2], %a; st.param.wb.b16 [arg], %b; "
			    "call twice, (arg);",
			    "\"enable_smem_spilling\"",
			    "'enable_smem_spilling' requires whole-program compilation" );
		}

		TEST( Calls, RejectsCacheOperatorsOnUnsupportedByValueParameters )
		{
			constexpr std::string_view message
			    = "cache operators on by-value call parameters are unsupported";
			expect_lift_error( ".func bad(.param .b32 v) { .reg .b32 %r; "
			                   "ld.param.ca.b32 %r, [v]; ret; }",
			    "ret;", "[v]", message, "v" );
			expect_lift_error( ".func (.param .b32 r) bad() { "
			                   "st.param::func.wb.b32 [r], 1; ret; }",
			    "ret;", "[r]", message, "r" );
			for ( const auto function : { ".func bad(.reg .b32 v) { ret; }",
			          ".func bad(.param .align 4 .b8 v[4]) { ret; }" } )
			{
				expect_lift_error( function,
				    ".param .b32 arg; st.param.cg.b32 [arg], %a; call bad, (arg);",
				    "[arg]", message, "arg" );
			}
			expect_lift_error( twice,
			    ".param .align 4 .b8 arg[4]; st.param.wt.b32 [arg], %a; call twice, "
			    "(arg);",
			    "[arg]", message, "arg" );
			expect_lift_error( ".func bad(.param .align 16 .b8 v[16]) { .reg .b128 %w; "
			                   "ld.param::func.cg.b128 %w, [v]; ret; }",
			    "ret;", "[v]", message, "v" );
			expect_lift_error( "",
			    ".reg .b128 %w; .param .align 16 .b8 out[16]; "
			    "ld.param.cg.b128 %w, [out];",
			    "[out]", message, "out" );
			expect_lift_error( ".extern .func (.param .align 16 .b8 r[16]) source();",
			    ".reg .b128 %w; .param .align 16 .b8 out[16]; "
			    "call (out), source; ld.param::func.cg.b128 %w, [out];",
			    "[out]", message, "out" );
			expect_lift_error( ".func sink(.param .b128 v) { ret; }",
			    ".reg .b128 %w; .param .b128 arg; "
			    "st.param.wt.b128 [arg], %w; call sink, (arg);",
			    "[arg]", message, "arg" );
		}

		TEST( Calls, RejectsIllegalCallsAndParameterAccesses )
		{
			constexpr std::string_view outside = ".func (.param .b32 r) outside();\n";
			expect_lift_error( outside, "call (%a), outside;", "outside;",
			    "function 'outside' has no definition in this module", "outside" );
			expect_lift_error(
			    twice, "call (%a), twice;", "twice;", "expected 1 argument", "twice" );
			expect_lift_error( twice, "call (%a), twice, (%x);", "%x)",
			    "expected a 32-bit argument", "%x" );
			expect_lift_error( twice, "call (%x), twice, (%a);", "%x)",
			    "expected a 32-bit result", "%x" );
			expect_lift_error( ".func nothing() { ret; }\n", "call (%a), nothing;",
			    "%a)", "function has no return value", "%a" );
			expect_lift_error( twice, "call (%a), twice, (%p);", "%p)",
			    "expected a 32-bit argument", "%p" );
			expect_lift_error( ".func stop() { exit; }\n", "ret;", "exit",
			    "exit inside device functions is unsupported" );
			expect_lift_error( "",
			    "{ .param .b32 staged; @%p st.param.b32 [staged], %a; }",
			    "st.param.b32",
			    "call argument and result parameters cannot be accessed by predicated "
			    "instructions" );
			expect_lift_error( ".func (.param .b32 r) peek() { .reg .b32 %v; "
			                   "ld.param.b32 %v, [r]; ret; }\n",
			    "ret;", "r]", "return parameters cannot be read", "r" );
			expect_lift_error(
			    ".func poke(.param .b32 v) { st.param.b32 [v], 1; ret; }\n", "ret;",
			    "v]", "input parameters are read-only", "v" );
			expect_lift_error( std::string( twice ), "call (%a), twice, (%a);",
			    "twice(", "device functions require sm_20 or newer", "twice", "sm_13" );
			constexpr std::string_view proto
			    = "proto: .callprototype (.param .b32 _) _ "
			      "(.param .b32 _);\n";
			expect_lift_error( "", "call %a, (%b);", "%a, (",
			    "expected a 64-bit address register", "%a" );
			expect_lift_error( "", "call %x, (%b);", "%x, (",
			    "indirect calls require a .callprototype or .calltargets label", "%x" );
			expect_lift_error( twice,
			    std::string( proto ) + "call (%a), twice, (%b), proto;", "proto;",
			    "direct calls cannot name a prototype or call targets", "proto" );
			expect_lift_error( "",
			    std::string( proto ) + "call (%a), %x, (%b, %b), proto;",
			    "%x, (%b, %b)", "expected 1 argument", "%x" );
			expect_lift_error( "",
			    "two: .callprototype (.param .b32 _, .param .b32 _) _ ();\n"
			    "call (%a, %b), %x, (), two;",
			    "_, .param", "multiple return parameters require the .reg state space",
			    "_" );
			expect_lift_error( ".func (.param .b32 a, .param .b32 b) two() { ret; }\n",
			    "ret;", "a, .param",
			    "multiple return parameters require the .reg state space", "a" );
			expect_lift_error( std::string( twice )
			        + ".func (.param .b64 r) wide(.param .b32 v) { ret; }\n",
			    "targets: .calltargets twice, wide;\ncall (%a), %x, (%b), targets;",
			    "wide;", "call targets must share one signature", "wide" );
			expect_lift_error( std::string( twice ), "add.u64 %x, twice, 1;",
			    "twice, 1", "function addresses are only supported by mov", "twice" );
			expect_lift_error( std::string( twice ), "mov.u32 %a, twice;", "twice;",
			    "function addresses require a 64-bit integer or bit-size type",
			    "twice" );
			expect_lift_error( ".func outside();\n", "mov.u64 %x, outside;", "outside;",
			    "function 'outside' has no definition in this module", "outside" );
			expect_lift_error( "", std::string( proto ) + "call (%a), %x, (%b), proto;",
			    "call (%a), %x", "'call' requires sm_20 or newer", "call", "sm_13" );
		}

		TEST( Calls, ExportsVisibleScalarDefinitionAndCallsItByName )
		{
			const auto output = emit(
			    ".visible .func (.param .b32 result) helper(.param .b32 value) {\n"
			    ".reg .b32 %v; ld.param.b32 %v, [value];\n"
			    "st.param.b32 [result], %v; ret; }\n",
			    "call (%a), helper, (7); ret;" );
			EXPECT_TRUE( output.contains( "extern \"C\" __device__ std::uint32_t "
			                              "helper(std::uint32_t kd_p0)\n{" ) )
			    << output;
			EXPECT_TRUE( output.contains( "= helper(std::uint32_t{7u});" ) ) << output;
			EXPECT_FALSE( output.contains( "kd_f0" ) ) << output;
		}

		TEST( Calls, ExportsDeviceLibraryWithoutKernel )
		{
			const auto parsed = ptx::parse_module( std::string( header )
			    + ".visible .func (.param .b32 r) bar(.param .b64 a, .param .b32 b) "
			      "{ st.param.b32 [r], 0; ret; }\n"
			      ".visible .func (.param .b32 r) array_mutator(.param .b64 a, "
			      ".param .b64 b) { st.param.b32 [r], 0; ret; }\n" );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			EXPECT_TRUE( lifted->kernels.empty() );
			const auto output = cuda::emit_cuda( *lifted );
			ASSERT_TRUE( output ) << output.error().message;
			EXPECT_TRUE( output->contains( "extern \"C\" __device__ std::uint32_t "
			                               "bar(std::uint64_t kd_p0, "
			                               "std::uint32_t kd_p1)\n{" ) )
			    << *output;
			EXPECT_TRUE( output->contains( "extern \"C\" __device__ std::uint32_t "
			                               "array_mutator(std::uint64_t kd_p0, "
			                               "std::uint64_t kd_p1)\n{" ) )
			    << *output;
		}

		TEST( Calls, ExportsArrayWrapperEvenWithoutAnAddressUse )
		{
			const auto output = emit(
			    ".visible .func kd_f0(.param .align 4 .b8 v[12]) { ret; }\n", "ret;" );
			EXPECT_TRUE( output.contains(
			    "extern \"C\" __device__ void kd_f0(kdx_b12_4 kdx_a0)\n{" ) )
			    << output;
			EXPECT_TRUE( output.contains( "kdx_f0(kdx_p0, kdx_p1);" ) ) << output;
		}

		TEST( Calls, KeepsPrivateAndUnrepresentableDefinitionsInternal )
		{
			const auto output = emit( ".visible .func reserved__name() { ret; }\n"
			                          ".func local_fn() { ret; }\n"
			                          ".visible .func narrow(.param .b16 v) { ret; }\n",
			    "call reserved__name; call local_fn; ret;" );
			EXPECT_TRUE( output.contains( "__device__ void kd_f0()\n{" ) ) << output;
			EXPECT_TRUE( output.contains( "__device__ void kd_f1()\n{" ) ) << output;
			EXPECT_TRUE(
			    output.contains( "__device__ void kd_f2(std::uint16_t kd_p0)" ) )
			    << output;
			EXPECT_FALSE( output.contains( "reserved__name" ) ) << output;
			EXPECT_FALSE( output.contains( "local_fn" ) ) << output;
			EXPECT_FALSE( output.contains( "narrow" ) ) << output;
		}

		TEST( Calls, DeclaresExternalFunctionsWithTheirSymbol )
		{
			const auto output = emit( ".extern .func (.param .b32 r) "
			                          "_Z7outsidej(.param .b32 v, .param .u64 w);\n"
			                          ".extern .func quiet();\n",
			    "call (%a), _Z7outsidej, (%b, %x);\ncall quiet;\nmov.u64 %x, "
			    "quiet;\nret;" );
			EXPECT_NE(
			    output.find( "extern \"C\" __device__ std::uint32_t "
			                 "_Z7outsidej(std::uint32_t kd_p0, std::uint64_t kd_p1);\n"
			                 "extern \"C\" __device__ void quiet();\n" ),
			    std::string::npos )
			    << output;
			EXPECT_NE( output.find( "= _Z7outsidej(" ), std::string::npos ) << output;
			EXPECT_NE( output.find( "quiet();" ), std::string::npos ) << output;
			EXPECT_NE( output.find( "reinterpret_cast<std::uint64_t>(&quiet)" ),
			    std::string::npos )
			    << output;
			EXPECT_EQ( output.find( "kd_f0" ), std::string::npos ) << output;
		}

		TEST( Calls, PreservesExternalArrayLayoutsAlongsideChunkedCalls )
		{
			using enum ir::width;
			struct layout
			{
				std::uint32_t bytes;
				std::uint32_t alignment;
				std::vector<ir::width> chunks;
			};
			const layout cases[]{ { 1, 1, { b8 } }, { 2, 2, { b16 } },
			    { 3, 1, { b32 } }, { 4, 4, { b32 } }, { 8, 8, { b64 } },
			    { 12, 4, { b64, b32 } }, { 16, 16, { b64, b64 } },
			    { 24, 8, { b64, b64, b64 } } };
			for ( const auto& [ bytes, alignment, chunks ] : cases )
			{
				SCOPED_TRACE( bytes );
				const auto array
				    = ".param .align " + std::to_string( alignment ) + " .b8 ";
				const auto size = "[" + std::to_string( bytes ) + "]";
				const auto parsed = ptx::parse_module( module_text(
				    ".extern .func (" + array + "r" + size + ") echo(" + array + "v"
				        + size + ", .param .b32 s, .param .b8 t[3]);\n",
				    array + "arg" + size + "; " + array + "out" + size
				        + "; .param .b8 tag[3];\n"
				          "proto: .callprototype ("
				        + array + "_" + size + ") _ (" + array + "_" + size
				        + ", .param .b32 _, .param .b8 _[3]);\n"
				          "list: .calltargets echo;\n"
				          "call (out), echo, (arg, %a, tag);\n"
				          "call (out), %x, (arg, %a, tag), proto;\n"
				          "call.uni (out), %x, (arg, %a, tag), list;\nret;" ) );
				ASSERT_TRUE( parsed ) << parsed.error().message;
				const auto lifted = ptx::lift( *parsed );
				ASSERT_TRUE( lifted ) << lifted.error().message;
				const auto& function = lifted->functions.front();
				ASSERT_TRUE( function.external_abi );
				const ir::parameter block{ b8, bytes, alignment };
				EXPECT_EQ( function.external_abi->parameters,
				    ( std::vector<ir::parameter>{
				        block, { b32, 4, 4 }, { b8, 3, 1 } } ) );
				EXPECT_EQ( function.external_abi->result, block );
				EXPECT_EQ( function.variables, chunks );
				ASSERT_EQ( function.results.size(), chunks.size() );

				const auto& kernel = lifted->kernels.front();
				const auto& call
				    = std::get<ir::call>( kernel.statements.front().operation );
				ASSERT_EQ( call.results.size(), chunks.size() );
				auto inputs = chunks;
				inputs.insert( inputs.end(), { b32, b32 } );
				ASSERT_EQ( function.parameters.size(), inputs.size() );
				ASSERT_EQ( call.arguments.size(), inputs.size() );
				for ( const auto index : { 1u, 2u } )
				{
					const auto& indirect = std::get<ir::indirect_call>(
					    kernel.statements.at( index ).operation );
					EXPECT_EQ( indirect.abi_function, 0u );
					EXPECT_EQ( indirect.parameters, inputs );
					EXPECT_EQ( indirect.result_types, chunks );
					EXPECT_EQ( indirect.results, call.results );
					ASSERT_EQ( indirect.arguments.size(), inputs.size() );
					for ( std::size_t i = 0; i < inputs.size(); ++i )
					{
						const auto argument = indirect.arguments[ i ];
						EXPECT_EQ(
						    kernel.expressions[ argument.index ].type,
						    inputs[ i ] );
					}
				}
				for ( std::size_t i = 0; i < inputs.size(); ++i )
				{
					const auto width = inputs[ i ];
					const auto n = ir::bit_count( width ) / 8u;
					EXPECT_EQ( function.parameters[ i ],
					    ( ir::parameter{ width, n, n } ) );
					EXPECT_EQ(
					    kernel.expressions[ call.arguments[ i ].index ].type,
					    width );
				}
				for ( std::size_t i = 0; i < chunks.size(); ++i )
				{
					EXPECT_EQ( function.results[ i ].index, i );
					EXPECT_EQ( kernel.variables[ call.results[ i ].index ],
					    chunks[ i ] );
				}
			}
		}

		TEST( Calls, UsesOriginalExternalArrayAddressesAndRuntimeTargets )
		{
			const auto output
			    = emit( ".extern .func pack(.param .align 4 .b8 v[4]);\n"
			            ".extern .func unpack(.param .align 4 .b8 v[4]);\n"
			            ".global .u64 ptr = unpack;\n",
			        ".param .align 4 .b8 arg[4];\n"
			        "proto: .callprototype _ (.param .align 4 .b8 _[4]);\n"
			        "list: .calltargets pack, unpack;\n"
			        "ld.global.u64 %x, [ptr];\ncall %x, (arg), proto;\n"
			        "mov.u64 %x, unpack;\ncall %x, (arg), list;\nret;" );
			EXPECT_NE( output.find(
			               "ptr[1] = { { reinterpret_cast<const void*>(&unpack) } };" ),
			    std::string::npos )
			    << output;
			const auto moved
			    = output.find( "kd_r2 = reinterpret_cast<std::uint64_t>(&unpack);" );
			ASSERT_NE( moved, std::string::npos ) << output;
			constexpr auto through_register = ")>(kd_r2), kd_r4);";
			EXPECT_LT( output.find( through_register ), moved ) << output;
			EXPECT_NE( output.find( through_register, moved ), std::string::npos )
			    << output;
		}

		TEST( Calls, UsesNativeArrayPointersButKeepsDirectAndMixedScalarCallsChunked )
		{
			const auto output
			    = emit( ".func inner(.param .align 4 .b8 v[12]) { ret; }\n"
			            ".func local_scalar(.param .b32 v) { ret; }\n"
			            ".extern .func ext_scalar(.param .b32 v);\n",
			        ".param .align 4 .b8 arg[12];\n"
			        "proto: .callprototype _ (.param .align 4 .b8 _[12]);\n"
			        "list: .calltargets local_scalar, ext_scalar;\n"
			        "call inner, (arg);\nmov.u64 %x, inner;\ncall %x, (arg), proto;\n"
			        "mov.u64 %x, ext_scalar;\ncall %x, (%a), list;\nret;" );
			EXPECT_NE( output.find( "    kd_f0(kd_r4, kd_r5);" ), std::string::npos )
			    << output;
			EXPECT_NE(
			    output.find( "kd_r2 = reinterpret_cast<std::uint64_t>(&kd_abi0);" ),
			    std::string::npos )
			    << output;
			EXPECT_NE(
			    output.find(
			        "reinterpret_cast<decltype(&kd_abi0)>(kd_r2), kd_r4, kd_r5);" ),
			    std::string::npos )
			    << output;
			EXPECT_NE( output.find(
			               "reinterpret_cast<void (*)(std::uint32_t)>(kd_r2)(kd_r0);" ),
			    std::string::npos )
			    << output;
		}

		TEST( Calls, KeepsNonRepresentableLocalArraysOnTheChunkAbi )
		{
			const auto output
			    = emit( ".func inner(.param .align 8 .b8 v[12]) { ret; }\n",
			        ".param .align 8 .b8 arg[12];\n"
			        "proto: .callprototype _ (.param .align 8 .b8 _[12]);\n"
			        "list: .calltargets inner;\nmov.u64 %x, inner;\n"
			        "call %x, (arg), proto;\ncall %x, (arg), list;\nret;" );
			EXPECT_NE(
			    output.find( "kd_r2 = reinterpret_cast<std::uint64_t>(&kd_f0);" ),
			    std::string::npos )
			    << output;
			constexpr auto chunk_call = "reinterpret_cast<void (*)(std::uint64_t, "
			                            "std::uint32_t)>(kd_r2)(kd_r4, kd_r5);";
			ASSERT_NE( output.find( chunk_call ), std::string::npos ) << output;
			EXPECT_NE( output.find( chunk_call ), output.rfind( chunk_call ) )
			    << output;
			EXPECT_FALSE( output.contains( "kd_b12_8" ) ) << output;
		}

		TEST( Calls, SharesNativeArrayLayoutsAcrossLocalAndExternalTargets )
		{
			using enum ir::width;
			const auto parsed = ptx::parse_module( module_text(
			    ".func (.param .b8 r[3]) inner(.param .align 4 .b8 v[12], "
			    ".param .b32 key) { ret; }\n"
			    ".extern .func (.param .b8 r[3]) pack(.param .align 4 .b8 v[12], "
			    ".param .b32 key);\n",
			    ".param .align 4 .b8 arg[12]; .param .b8 out[3];\n"
			    "proto: .callprototype (.param .b8 _[3]) _ "
			    "(.param .align 4 .b8 _[12], .param .b32 _);\n"
			    "list: .calltargets inner, pack;\nreverse: .calltargets pack, inner;\n"
			    "call (out), inner, (arg, %a);\n"
			    "call (out), %x, (arg, %a), proto;\n"
			    "call (out), %x, (arg, %a), list;\n"
			    "call (out), %x, (arg, %a), reverse;\nret;" ) );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			ASSERT_EQ( lifted->functions.size(), 2u );
			EXPECT_FALSE( lifted->functions.front().external );
			EXPECT_TRUE( lifted->functions.back().external );
			for ( const auto& function : lifted->functions )
			{
				ASSERT_TRUE( function.external_abi );
				EXPECT_EQ( function.external_abi->parameters,
				    ( std::vector<ir::parameter>{
				        { b8, 12, 4 }, { b32, 4, 4 } } ) );
				EXPECT_EQ(
				    function.external_abi->result, ( ir::parameter{ b8, 3, 1 } ) );
			}
			const auto& statements = lifted->kernels.front().statements;
			const auto& direct = std::get<ir::call>( statements.front().operation );
			ASSERT_EQ( direct.arguments.size(), 3u );
			ASSERT_EQ( direct.results.size(), 1u );
			for ( const auto index : { 1u, 2u, 3u } )
			{
				const auto& call = std::get<ir::indirect_call>(
				    statements.at( index ).operation );
				ASSERT_TRUE( call.abi_function );
				EXPECT_LT( *call.abi_function, lifted->functions.size() );
				EXPECT_EQ(
				    call.parameters, ( std::vector<ir::width>{ b64, b32, b32 } ) );
				EXPECT_EQ( call.result_types, ( std::vector<ir::width>{ b32 } ) );
				EXPECT_EQ( call.results, direct.results );
			}
		}

		TEST( Calls, RejectsIncompatibleOrMissingIndirectArrayAbis )
		{
			constexpr auto external = ".extern .func pack(.param .align 4 .b8 v[4]);\n";
			constexpr auto local = ".func inner(.param .align 4 .b8 v[4]) { ret; }\n";
			constexpr auto prototype
			    = ".param .align 4 .b8 arg[4];\n"
			      "proto: .callprototype _ (.param .align 4 .b8 _[4]);\n"
			      "call %x, (arg), proto;";
			constexpr auto unknown
			    = "array call prototype requires a matching function declaration or "
			      "definition";
			expect_lift_error( "", prototype, "proto;", unknown, "proto" );
			expect_lift_error( ".extern .func pack(.param .b8 v[4]);\n", prototype,
			    "proto;", unknown, "proto" );
			expect_lift_error( ".func inner(.param .b32 v) { ret; }\n", prototype,
			    "proto;", unknown, "proto" );
			expect_lift_error( std::string( external )
			        + ".func inner(.param .align 2 .b8 v[4]) { ret; }\n",
			    ".param .align 4 .b8 arg[4]; list: .calltargets inner, pack;\n"
			    "call %x, (arg), list;",
			    "pack;", "call targets must share one signature", "pack" );
			expect_lift_error( std::string( local ) + external,
			    ".param .b8 arg[4]; list: .calltargets inner, pack;\n"
			    "call %x, (arg), list;",
			    "arg),", "expected a .param array with matching alignment", "arg" );
			expect_lift_error( local,
			    ".param .b8 arg[4]; proto: .callprototype _ (.param .align 4 .b8 "
			    "_[4]);\n"
			    "call %x, (arg), proto;",
			    "arg),", "expected a .param array with matching alignment", "arg" );
			expect_lift_error(
			    std::string( external ) + ".extern .func other(.param .b8 v[4]);\n",
			    ".param .align 4 .b8 arg[4]; list: .calltargets pack, other;\n"
			    "call %x, (arg), list;",
			    "other;", "call targets must share one signature", "other" );
			expect_lift_error( external,
			    ".param .b8 arg[4]; list: .calltargets pack;\ncall %x, (arg), list;",
			    "arg),", "expected a .param array with matching alignment", "arg" );
			expect_lift_error( external,
			    "proto: .callprototype _ (.param .align 4 .b8 _[4]);\n"
			    "call %x, (%a), proto;",
			    "%a),", "expected a 4-byte .param variable", "%a" );
			expect_lift_error(
			    ".extern .func (.param .b8 r[3]) fetch(.param .b32 k);\n",
			    ".param .align 4 .b8 arg[4]; .param .b8 out[3];\n"
			    "list: .calltargets fetch;\ncall (out), %x, (arg), list;",
			    "arg),", "expected a scalar .param variable", "arg" );
			expect_lift_error( ".extern .func (.param .align 4 .b8 r[4]) fetch();\n",
			    ".param .b8 out[4]; list: .calltargets fetch;\n"
			    "call (out), %x, (), list;",
			    "out),", "expected a .param array with matching alignment", "out" );
			expect_lift_error( ".extern .func (.param .b8 r[3]) fetch();\n",
			    ".param .b8 out[4]; proto: .callprototype (.param .b8 _[3]) _ ();\n"
			    "call (out), %x, (), proto;",
			    "out),", "expected a 3-byte .param variable", "out" );
		}

		TEST( Calls, RejectsExternalFunctionsWithoutAnExactDeclaration )
		{
			expect_lift_error( ".extern .func (.param .b16 r) narrow();\n", "ret;",
			    "r) narrow",
			    "external function parameters must be 32- or 64-bit scalars: NVCC "
			    "passes "
			    "narrower values as .b32",
			    "r" );
			expect_lift_error( ".extern .func held(.reg .b32 v);\n", "ret;", "v);",
			    "'.reg' parameters of external functions are unsupported", "v" );
			expect_lift_error( ".extern .func bytes(.param .align 8 .b8 v[12]);\n",
			    "ret;", "v[12]",
			    "external array size must be a multiple of its alignment", "v" );
			expect_lift_error( ".extern .func bytes(.param .b8 v[4], "
			                   ".param .align 8 .b32 s);\n",
			    "ret;", "s);", "external scalar parameters must be naturally aligned",
			    "s" );
			expect_lift_error( ".extern .func (.param .align 32 .b8 r[32]) bytes();\n",
			    "ret;", "r[32]",
			    "external array alignment must be 1, 2, 4, 8, or 16 bytes", "r" );
			expect_lift_error( ".extern .func bytes(.param .align 4 .b8 v[4]);\n",
			    ".param .b8 arg[4]; call bytes, (arg);", "arg);",
			    "expected a .param array with matching alignment", "arg" );
			expect_lift_error( ".extern .func bytes(.param .align 4 .b8 v[4]);\n",
			    "call bytes, (%a);", "%a);", "expected a 4-byte .param variable",
			    "%a" );
			expect_lift_error( ".extern .func (.param .b8 r[3]) bytes();\n",
			    ".param .b8 out[4]; call (out), bytes;", "out),",
			    "expected a 3-byte .param variable", "out" );
			expect_lift_error( ".extern .func (.reg .b32 a, .reg .b32 b) two();\n",
			    "ret;", "b) two", "external functions return at most one value", "b" );
			const auto text
			    = module_text( ".extern .func $odd();\n", "call $odd;\nret;" );
			const auto parsed = ptx::parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_TRUE( lifted ) << lifted.error().message;
			const auto emitted = cuda::emit_cuda( *lifted );
			ASSERT_FALSE( emitted );
			expect_span( emitted.error(), text, "$odd()", "$odd",
			    "external function name cannot be represented as a CUDA C++ "
			    "identifier" );
		}

		constexpr std::string_view selectors
		    = ".func (.param .b32 r) add_one(.param .b32 v)\n{\n.reg .b32 %v;\n"
		      "ld.param.b32 %v, [v];\nadd.u32 %v, %v, 1;\nst.param.b32 [r], %v;\nret;\n}\n"
		      ".func (.param .b32 r) twice(.param .b32 v)\n{\n.reg .b32 %v;\n"
		      "ld.param.b32 %v, [v];\nadd.u32 %v, %v, %v;\nst.param.b32 [r], "
		      "%v;\nret;\n}\n";

		TEST( Calls, ParsesPrototypesAndCallTargetsForIndirectCalls )
		{
			const auto text = module_text( selectors,
			    "mov.u64 %x, twice;\n"
			    "{\n.param .b32 param0;\nst.param.b32 [param0+0], %a;\n.param .b32 "
			    "retval0;\n"
			    "prototype_0 : .callprototype (.param .b32 _) _ (.param .b32 _);\n"
			    "call (retval0), \n%x, \n(\nparam0\n)\n, prototype_0;\n"
			    "ld.param.b32 %b, [retval0+0];\n}\n"
			    "targets: .calltargets add_one, twice;\n"
			    "call.uni (%b), %x, (%a), targets;\nret;" );
			const auto parsed = ptx::parse_module( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			const auto& kernel = parsed->entries[ 2 ];
			ASSERT_EQ( kernel.prototypes.size(), 1u );
			EXPECT_EQ( kernel.prototypes[ 0 ].name, "prototype_0" );
			ASSERT_EQ( kernel.prototypes[ 0 ].results.size(), 1u );
			EXPECT_EQ( kernel.prototypes[ 0 ].parameters[ 0 ].type,
			    ( ptx::scalar_type{ ptx::type_class::bit, 32 } ) );
			ASSERT_EQ( kernel.call_targets.size(), 1u );
			EXPECT_EQ( kernel.call_targets[ 0 ].functions,
			    ( std::vector<ptx::function_id>{ { 0 }, { 1 } } ) );
			const auto& moved
			    = std::get<ptx::move_value>( kernel.instructions[ 0 ].operation );
			EXPECT_EQ( std::get<ptx::function_id>( moved.source.value ),
			    ptx::function_id{ 1 } );
			const auto& through_prototype
			    = std::get<ptx::call>( kernel.instructions[ 2 ].operation );
			EXPECT_EQ( std::get<ptx::register_id>( through_prototype.callee.value ),
			    ptx::register_id{ 2 } );
			ASSERT_TRUE( through_prototype.signature );
			EXPECT_EQ( through_prototype.signature->kind,
			    ptx::call_signature_kind::prototype );
			EXPECT_EQ( text.substr( through_prototype.signature->span.offset,
			               through_prototype.signature->span.length ),
			    "prototype_0" );
			const auto& through_targets
			    = std::get<ptx::call>( kernel.instructions[ 4 ].operation );
			EXPECT_TRUE( through_targets.uniform );
			ASSERT_TRUE( through_targets.signature );
			EXPECT_EQ(
			    through_targets.signature->kind, ptx::call_signature_kind::targets );
			EXPECT_EQ( through_targets.signature->index, 0u );
		}

		TEST( Calls, StagesCachedIndirectCallsThroughTheRuntimeTargetOnly )
		{
			for ( const auto signature : {
			          "sig: .callprototype (.param .b32 _) _ (.param .b32 _);",
			          "sig: .calltargets add_one, twice;",
			      } )
			{
				SCOPED_TRACE( signature );
				const auto parsed = ptx::parse_module( module_text( selectors,
				    std::string( signature )
				        + "\nmov.u64 %x, add_one; @%p mov.u64 %x, twice;\n"
				          ".param .b32 arg, out, plain, other;\n"
				          "st.param.b32 [arg], %a; call (out), %x, (arg), sig;\n"
				          "ld.param.cg.u32 %b, [out];\n"
				          "st.weak.param::func.b32 [plain], %b;\n"
				          "call.uni (other), %x, (plain), sig;\n"
				          "ld.weak.param::func.b32 %a, [other]; ret;" ) );
				ASSERT_TRUE( parsed ) << parsed.error().message;
				const auto lifted = ptx::lift( *parsed );
				ASSERT_TRUE( lifted ) << lifted.error().message;
				const auto& caller = lifted->kernels.at( 0 );
				const auto& call = std::get<ir::indirect_call>(
				    caller.statements.at( 3 ).operation );
				const auto& ordinary = std::get<ir::indirect_call>(
				    caller.statements.at( 6 ).operation );
				EXPECT_FALSE( ordinary.staging );
				const auto& target = std::get<ir::variable_read>(
				    caller.expressions.at( call.target.index ).operation );
				EXPECT_EQ(
				    caller.variable_names.at( target.variable.index ), "%x" );
				ASSERT_TRUE( call.staging );
				EXPECT_FALSE( call.staging->uniform );
				ASSERT_EQ( call.staging->arguments.size(), 1u );
				const auto& argument
				    = call.staging->arguments.front().transfers.at( 0 );
				EXPECT_EQ( argument.bits, ir::width::b32 );
				EXPECT_EQ( argument.type, ir::memory_type::bits );
				EXPECT_EQ( argument.access, ir::memory_access::weak );
				ASSERT_TRUE( call.staging->result );
				const auto& result = call.staging->result->transfers.at( 0 );
				EXPECT_EQ( result.access, ir::memory_access::cache_global );
				EXPECT_EQ( result.type, ir::memory_type::unsigned_integer );

				const auto output = cuda::emit_cuda( *lifted );
				ASSERT_TRUE( output ) << output.error().message;
				SCOPED_TRACE( *output );
				const auto pos = output->find( "asm volatile(" );
				ASSERT_NE( pos, std::string::npos );
				const auto assembly = std::string_view( *output ).substr( pos );
				EXPECT_TRUE( assembly.contains( "st.param.b32 [" ) );
				EXPECT_TRUE( assembly.contains( "], %2; call (" ) );
				EXPECT_TRUE( assembly.contains( "), %1, (" ) );
				EXPECT_TRUE( assembly.contains( "ld.param.cg.u32 %0, [" ) );
				constexpr std::string_view cast
				    = "reinterpret_cast<std::uint32_t (*)(std::uint32_t)>(";
				const auto ordinary_pos = assembly.find( cast );
				ASSERT_NE( ordinary_pos, std::string_view::npos );
				const auto start = ordinary_pos + cast.size();
				const auto pointer
				    = assembly.substr( start, assembly.find( ')', start ) - start );
				EXPECT_TRUE( assembly.substr( 0, ordinary_pos )
				        .contains( "\"l\"(" + std::string( pointer ) + ")" ) );
				EXPECT_EQ( assembly.find( "asm volatile(", 1 ), std::string::npos );
			}
		}

		TEST( Calls, RendersIndirectCallsThroughFunctionPointers )
		{
			const auto output = emit( selectors,
			    "mov.u64 %x, add_one;\n"
			    "{\n.param .b32 param0;\nst.param.b32 [param0+0], %a;\n.param .b32 "
			    "retval0;\n"
			    "proto: .callprototype (.param .b32 _) _ (.param .b32 _);\n"
			    "call (retval0), %x, (param0), proto;\nld.param.b32 %b, "
			    "[retval0+0];\n}\n"
			    "mov.u64 %x, twice;\n"
			    "targets: .calltargets add_one, twice;\n@%p call (%b), %x, (7), "
			    "targets;\nret;" );
			EXPECT_NE(
			    output.find( "    kd_r2 = reinterpret_cast<std::uint64_t>(&kd_f0);\n" ),
			    std::string::npos )
			    << output;
			EXPECT_NE( output.find( "    kd_r5 = reinterpret_cast<std::uint32_t "
			                        "(*)(std::uint32_t)>(kd_r2)(kd_r4);\n" ),
			    std::string::npos )
			    << output;
			EXPECT_NE(
			    output.find( "    if (kd_r3) kd_r1 = reinterpret_cast<std::uint32_t "
			                 "(*)(std::uint32_t)>(kd_r2)(std::uint32_t{7u});\n" ),
			    std::string::npos )
			    << output;
		}

		TEST( Calls, IndirectCallTableArraysKeepTheGuardAndRuntimePointer )
		{
			for ( const auto space : { ".global", ".const" } )
			{
				for ( const bool local : { false, true } )
				{
					const auto table = std::string( space )
					    + " .u64 choices[2] = { twice, add_one };\n";
					const auto text = module_text(
					    std::string( selectors ) + ( local ? "" : table ),
					    ( local ? table : "" )
					        + ".reg .b64 %base;\nmov.u32 %a, %tid.x;\n"
					          "setp.lt.u32 %p, %a, 16;\nmov.b32 %b, "
					          "0x80fe017d;\n"
					          "and.b32 %a, %a, 1;\nmul.wide.u32 %x, %a, 8;\n"
					          "mov.u64 %base, choices;\nadd.u64 %x, %base, "
					          "%x;\nld"
					        + space
					        + ".u64 %x, [%x];\n"
					          "@%p call (%b), %x, (%a), choices;\nret;" );
					SCOPED_TRACE( text );
					const auto parsed = ptx::parse_module( text );
					ASSERT_TRUE( parsed ) << parsed.error().message;
					const auto& kernel = parsed->entries.at( 2 );
					const auto& call = std::get<ptx::call>(
					    kernel.instructions.at( 8 ).operation );
					ASSERT_TRUE( call.signature );
					ASSERT_EQ( call.signature->kind,
					    ptx::call_signature_kind::targets );
					const auto& list
					    = kernel.call_targets.at( call.signature->index );
					EXPECT_EQ( list.functions,
					    ( std::vector<ptx::function_id>{ { 1 }, { 0 } } ) );
					const auto lifted = ptx::lift( *parsed );
					ASSERT_TRUE( lifted ) << lifted.error().message;
					const auto output = cuda::emit_cuda( *lifted );
					ASSERT_TRUE( output ) << output.error().message;
					EXPECT_TRUE( output->contains(
					    "if (kd_r3) kd_r1 = reinterpret_cast<std::uint32_t "
					    "(*)(std::uint32_t)>(kd_r2)(kd_r0);" ) )
					    << *output;
				}
			}
		}

		TEST( Calls, IndirectCallTableArraysRejectMismatchedSignatures )
		{
			const auto functions = std::string( twice )
			    + ".func (.param .b32 r) other(.param .b64 v) { ret; }\n";
			expect_lift_error(
			    functions + ".global .u64 choices[2] = { twice, other };\n",
			    "ld.global.u64 %x, [choices];\ncall (%b), %x, (%a), choices;",
			    "other };", "call targets must share one signature", "other" );
			expect_lift_error( functions,
			    ".const .u64 choices[2] = { other, twice };\n"
			    "ld.const.u64 %x, [choices+8];\ncall (%b), %x, (%a), choices;",
			    "twice };", "call targets must share one signature", "twice" );
		}

		TEST( Calls, ReturnsMultipleRegisterResultsAsStructs )
		{
			const auto output
			    = emit( ".func (.reg .b32 low, .reg .b64 high) split(.reg .b64 v, "
			            ".param .b32 s)\n{\n"
			            ".reg .b32 %s;\nld.param.b32 %s, [s];\ncvt.u32.u64 low, v;\n"
			            "add.u32 low, low, %s;\nmov.b64 high, v;\nret;\n}\n",
			        "{ .param .b32 s; st.param.b32 [s], %b; call (%a, %x), split, (%x, "
			        "s); }\n"
			        "pair: .callprototype (.reg .b32 _, .reg .b64 _) _ (.reg .b64 _, "
			        ".param .b32 "
			        "_);\n"
			        "mov.u64 %x, split;\ncall (%b, %x), %x, (%x, 3), pair;\nret;" );
			EXPECT_NE( output.find( "struct kd_t32_64\n{\n    std::uint32_t v0;\n"
			                        "    std::uint64_t v1;\n};\n" ),
			    std::string::npos )
			    << output;
			EXPECT_NE( output.find( "__device__ kd_t32_64 kd_f0(std::uint64_t kd_p0, "
			                        "std::uint32_t kd_p1)\n{\n" ),
			    std::string::npos )
			    << output;
			EXPECT_NE( output.find( "    kd_r2 = kd_p0;\n    kd_r3 = kd_p1;\n" ),
			    std::string::npos )
			    << output;
			EXPECT_NE( output.find( "    return kd_t32_64{ kd_r0, kd_r1 };\n}\n" ),
			    std::string::npos )
			    << output;
			EXPECT_NE(
			    output.find( "    { const kd_t32_64 kd_results = kd_f0(kd_r2, kd_r4); "
			                 "kd_r0 = kd_results.v0; kd_r2 = kd_results.v1; };\n" ),
			    std::string::npos )
			    << output;
			EXPECT_NE( output.find(
			               "{ const kd_t32_64 kd_results = reinterpret_cast<kd_t32_64 "
			               "(*)(std::uint64_t, std::uint32_t)>(kd_r2)(kd_r2, "
			               "std::uint32_t{3u}); kd_r1 = kd_results.v0; kd_r2 = "
			               "kd_results.v1; };\n" ),
			    std::string::npos )
			    << output;
		}
	}
}
