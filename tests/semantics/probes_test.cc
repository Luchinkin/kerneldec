#include "entry_opcodes.hh"
#include "probes.hh"

#include "forms/families.hh"
#include "ptx/instruction_table.hh"

#include <kerneldec/cuda/emit.hh>
#include <kerneldec/ptx/lift.hh>
#include <kerneldec/ptx/module.hh>

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <cstdint>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kerneldec::semantics
{
	TEST( GeneratedSemantics, OpcodeProofChecksEachKernelInBothModules )
	{
		probe_module shard;
		auto& first = shard.forms.emplace_back();
		first.name = "probe_1";
		first.instruction = "add.u32 a,b,c; sub.u32 c,a,b; @p add.u32 a,b,c;";
		auto& second = shard.forms.emplace_back();
		second.name = "probe_10";
		second.instruction = "sub.u32 c,a,b;";
		std::ostringstream entries;
		write_entry_opcodes( entries, shard );
		EXPECT_EQ( entries.view(), "probe_1 add.u32\nprobe_1 sub.u32\nprobe_10 sub.u32\n" );

		constexpr auto correct = R"(
.visible .entry probe_1(.param .u64 arg)
.reqntid 32,1,1
{
    .reg .b32 %r<4>;
    // begin inline asm
    { $L__BB0_4: @!%p1 /* guard */ add.u32 %r1,%r2,%r3; }
    mov.b64 {%r1,%r2}, %rd1;
    @%p2 sub.u32 %r3,%r1,%r2;
    ret;
}
.visible .entry probe_10() { sub.u32 a,b,c; ret; }
)";
		const auto check = [ & ]( std::string_view original, std::string_view recompiled )
		{
			std::ostringstream errors, report;
			const bool valid = check_entry_opcodes( entries.view(),
			    "add.u32;\nsub.u32;\n", original, recompiled, errors, report );
			EXPECT_EQ( valid, errors.view().empty() ) << errors.view();
			return valid;
		};
		EXPECT_TRUE( check( correct, correct ) );

		// Same module-wide set, even the same total multiplicity of each opcode.
		constexpr auto swapped = R"(
.entry probe_1() { sub.u32 a,b,c; }
.entry probe_10() { add.u32 a,b,c; sub.u32 a,b,c; }
)";
		constexpr auto lost = R"(
.entry probe_1() { add.u32 a,b,c; sub.u32 a,b,c; }
.entry probe_10() { ret; }
)";
		EXPECT_FALSE( check( correct, swapped ) );
		EXPECT_FALSE( check( swapped, correct ) );
		EXPECT_FALSE( check( correct, lost ) );
		EXPECT_FALSE( check( lost, correct ) );
	}

	TEST( GeneratedSemantics, OnlyInstructionPositionsProveAnEntryOpcode )
	{
		constexpr auto original = ".entry probe_7() { bar.sync 0; }";
		for ( const auto decoy :
		    { ".entry probe_7() { ret; } .func helper() { bar.sync 0; }",
		        ".entry probe_7() { // }; bar.sync 0;\n ret; }",
		        ".entry probe_7() { /* }; .entry probe_7() { bar.sync 0; */ ret; }",
		        ".entry probe_7() { .pragma \"}; bar.sync 0;\"; ret; }",
		        ".entry probe_7() { bar.sync: ret; }",
		        ".entry probe_7() { @!bar.sync ret; }",
		        ".entry probe_7() { call.uni\n bar.sync, (); }",
		        ".entry probe_7() { mov.b64 {\n bar.sync, b}, d; }",
		        ".entry probe_7() { bar.sync.aligned 0; }",
		        ".entry probe_7() { ret; } .entry probe_7() { bar.sync 0; }" } )
		{
			SCOPED_TRACE( decoy );
			std::ostringstream errors, report;
			EXPECT_FALSE( check_entry_opcodes( "probe_7 bar.sync\n", "bar.sync;\n",
			    original, decoy, errors, report ) );
			EXPECT_TRUE( errors.view().contains( "probe_7" ) ) << errors.view();
		}
	}

	TEST( GeneratedSemantics, InvalidOpcodeManifestsAreDiagnosed )
	{
		constexpr auto text = ".entry probe_1() { add.u32 a,b,c; sub.u32 a,b,c; }";
		const auto rejected = [ & ]( std::string_view entries, std::string_view opcodes )
		{
			std::ostringstream errors, report;
			EXPECT_FALSE(
			    check_entry_opcodes( entries, opcodes, text, text, errors, report ) )
			    << entries << opcodes;
			EXPECT_FALSE( errors.view().empty() );
		};
		for ( const auto entries : { "", "\n", "probe_1", "probe_1\tadd.u32\n",
		          "probe_1  add.u32\n", "probe_1 add.u32;\n", "probe_1 add.u32 extra\n",
		          "probe_1 add.u32\n\n", "probe_1 add.u32\nprobe_1 add.u32\n",
		          "probe_1 add.u32\nprobe_1 sub.u32\n", "probe_2 add.u32\n" } )
		{
			rejected( entries, "add.u32;\n" );
		}
		for ( const auto opcodes :
		    { "", "add.u32", "add.u32;\nadd.u32;\n", "add.u32;\nsub.u32;\n" } )
		{
			rejected( "probe_1 add.u32\n", opcodes );
		}
	}

	TEST( GeneratedSemantics, SharedCallTargetsBelongToEachModule )
	{
		// Equal-width scalar and packed arguments require different callees.
		auto calls = call_forms();
		std::vector<form> selected;
		selected.reserve( 3 );
		for ( const auto spelling :
		    { "st.param.wb.b32", "st.param.wb.v4.b8", "st.param::func.wb.b32" } )
		{
			const auto it = std::find_if( calls.begin(), calls.end(),
			    [ spelling ]( const form& item )
			    { return item.spelling == spelling; } );
			ASSERT_NE( it, calls.end() ) << spelling;
			it->name = "probe_" + std::to_string( selected.size() );
			selected.push_back( std::move( *it ) );
		}
		ASSERT_EQ(
		    selected.front().shared_declaration, selected.back().shared_declaration );
		ASSERT_NE( selected.front().shared_declaration, selected[ 1 ].shared_declaration );

		const auto check = []( std::span<const form> shard, std::ptrdiff_t helpers )
		{
			const auto text = generate_module( shard );
			const auto parsed = ptx::parse_module( text );
			ASSERT_TRUE( parsed.has_value() ) << parsed.error().message;
			EXPECT_EQ( std::count_if( parsed->entries.begin(), parsed->entries.end(),
			               []( const ptx::entry& entry )
			               { return entry.kind == ptx::entry_kind::function; } ),
			    helpers );
			const auto lifted = ptx::lift( *parsed );
			ASSERT_TRUE( lifted.has_value() ) << lifted.error().message;
			const auto emitted = cuda::emit_cuda( *lifted );
			ASSERT_TRUE( emitted.has_value() ) << emitted.error().message;
			for ( const auto& item : shard )
			{
				ASSERT_FALSE( item.shared_declaration.empty() );
				EXPECT_LT( text.find( item.shared_declaration ),
				    text.find( ".entry " + item.name + "(" ) );
				EXPECT_NE( emitted->find( item.name + "(" ), std::string::npos );
			}
		};
		check( selected, 2 );
		std::reverse( selected.begin(), selected.end() );
		check( std::span( selected ).first( 1 ), 1 );
		check( std::span( selected ).subspan( 1 ), 2 );
	}

	TEST( GeneratedSemantics, EveryFormParsesLiftsAndEmits )
	{
		auto table = forms();
		for ( const auto& item : table )
		{
			SCOPED_TRACE( item.spelling + ": " + item.instruction );
			const auto text = generate_module( std::span( &item, 1 ) );
			const auto parsed = ptx::parse_module( text );
			ASSERT_TRUE( parsed.has_value() ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_TRUE( lifted.has_value() ) << lifted.error().message;
			const auto emitted = cuda::emit_cuda( *lifted );
			ASSERT_TRUE( emitted.has_value() ) << emitted.error().message;
			EXPECT_NE( emitted->find( item.name + "(" ), std::string::npos );
		}
		const auto check_coverage = []( std::string_view opcode )
		{
			return opcode.starts_with( "cp.async.bulk." )
			    || opcode.starts_with( "cp.reduce.async.bulk." )
			    || opcode.starts_with( "applypriority.async.bulk." )
			    || opcode.starts_with( "multimem." ) || opcode.starts_with( "fabric." );
		};
		std::vector<std::string> doc_opcodes;
		const auto form_count = table.size();
		std::size_t sharded = 0;
		for ( const auto& shard : probe_modules( std::move( table ) ) )
		{
			SCOPED_TRACE( shard.stem );
			for ( const auto& item : shard.forms )
			{
				EXPECT_EQ( item.target, shard.target ) << item.name;
				EXPECT_EQ( item.target_variant, shard.target_variant ) << item.name;
				EXPECT_EQ( item.doc_derived, shard.doc_derived ) << item.name;
			}
			EXPECT_FALSE( shard.forms.empty() );
			EXPECT_LE( shard.forms.size(), module_form_limit );
			sharded += shard.forms.size();
			const auto text = generate_module( shard.forms );
			EXPECT_NE( text.find( "\n.target sm_"
			               + target_name( shard.target, shard.target_variant ) + "\n" ),
			    std::string::npos );
			if ( shard.doc_derived )
			{
				auto expected = expected_opcodes( shard );
				EXPECT_FALSE( expected.empty() );
				const auto present = statement_opcodes( text );
				for ( auto& opcode : expected )
				{
					EXPECT_TRUE( std::binary_search(
					    present.begin(), present.end(), opcode ) )
					    << opcode;
					if ( check_coverage( opcode ) )
					{
						doc_opcodes.push_back( std::move( opcode ) );
					}
				}
			}
			const auto parsed = ptx::parse_module( text );
			ASSERT_TRUE( parsed.has_value() ) << parsed.error().message;
			const auto lifted = ptx::lift( *parsed );
			ASSERT_TRUE( lifted.has_value() ) << lifted.error().message;
			const auto emitted = cuda::emit_cuda( *lifted );
			ASSERT_TRUE( emitted.has_value() ) << emitted.error().message;
		}
		EXPECT_EQ( sharded, form_count );

		std::sort( doc_opcodes.begin(), doc_opcodes.end() );
		for ( const auto family : ptx::instruction_rules() )
		{
			for ( const auto& rule : family )
			{
				if ( !rule.doc_derived || !check_coverage( rule.mnemonic ) )
				{
					continue;
				}
				auto opcode = rule.mnemonic;
				std::string typed;
				// Non-tensor bulk reductions store their exact type separately.
				if ( rule.types.classes != 0 )
				{
					ASSERT_TRUE( std::has_single_bit( rule.types.classes ) )
					    << opcode;
					ASSERT_EQ(
					    rule.types.minimum_bits, rule.types.maximum_bits )
					    << opcode;
					const ptx::scalar_type type{
					    static_cast<ptx::type_class>(
					        std::countr_zero( rule.types.classes ) ),
					    static_cast<std::uint8_t>( rule.types.minimum_bits ) };
					typed = ptx::mnemonic_name( { &rule, { type }, 1 } );
					opcode = typed;
				}
				EXPECT_TRUE( std::binary_search(
				    doc_opcodes.begin(), doc_opcodes.end(), opcode ) )
				    << "Missing doc-derived probe for " << opcode;
			}
		}
	}
}
