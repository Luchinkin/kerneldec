#include "ptx/lexer.hh"

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <string>
#include <string_view>
#include <utility>

namespace kerneldec::ptx
{
	namespace
	{
		void expect_tokens( std::string_view source,
		    std::initializer_list<std::pair<token_kind, std::string_view>> expected,
		    bool module_body = false )
		{
			lexer input( source );
			if ( module_body )
			{
				input.begin_module_body();
			}
			std::size_t end{};
			for ( const auto& [ kind, text ] : expected )
			{
				const auto value = input.next();
				ASSERT_TRUE( value ) << value.error().message;
				EXPECT_EQ( value->kind, kind ) << text;
				EXPECT_EQ( value->text, text );
				EXPECT_EQ( value->span.offset, source.find( text, end ) );
				EXPECT_EQ( value->span.length, text.size() );
				EXPECT_EQ( value->text.data(), source.data() + value->span.offset );
				end = value->span.offset + value->span.length;
			}
			const auto eof = input.next();
			ASSERT_TRUE( eof ) << eof.error().message;
			EXPECT_EQ( eof->kind, token_kind::end );
			EXPECT_TRUE( eof->text.empty() );
			EXPECT_EQ( eof->span.offset, source.size() );
			EXPECT_EQ( eof->span.length, 0u );
		}

		TEST( Lexer, RecognizesEveryPunctuationWithoutWhitespace )
		{
			expect_tokens( ".,;:(){}[]<>@!|+-",
			    { { token_kind::dot, "." }, { token_kind::comma, "," },
			        { token_kind::semicolon, ";" }, { token_kind::colon, ":" },
			        { token_kind::left_paren, "(" }, { token_kind::right_paren, ")" },
			        { token_kind::left_brace, "{" }, { token_kind::right_brace, "}" },
			        { token_kind::left_bracket, "[" },
			        { token_kind::right_bracket, "]" }, { token_kind::less, "<" },
			        { token_kind::greater, ">" }, { token_kind::at, "@" },
			        { token_kind::bang, "!" }, { token_kind::pipe, "|" },
			        { token_kind::plus, "+" }, { token_kind::minus, "-" } } );
		}

		TEST( Lexer, RecognizesDeclarationsRegisterBanksAndDottedInstructions )
		{
			expect_tokens( ".visible .entry kernel(.param .u64 ptr){.reg .b32 %r<7>;"
			               "ld.param.u32 %r1,[ptr];mov.u32 %r2,%ctaid.x;"
			               "@!%p1 bra $done;$done:ret;}",
			    { { token_kind::identifier, ".visible" },
			        { token_kind::identifier, ".entry" },
			        { token_kind::identifier, "kernel" },
			        { token_kind::left_paren, "(" },
			        { token_kind::identifier, ".param" },
			        { token_kind::identifier, ".u64" },
			        { token_kind::identifier, "ptr" }, { token_kind::right_paren, ")" },
			        { token_kind::left_brace, "{" }, { token_kind::identifier, ".reg" },
			        { token_kind::identifier, ".b32" },
			        { token_kind::identifier, "%r" }, { token_kind::less, "<" },
			        { token_kind::integer, "7" }, { token_kind::greater, ">" },
			        { token_kind::semicolon, ";" },
			        { token_kind::identifier, "ld.param.u32" },
			        { token_kind::identifier, "%r1" }, { token_kind::comma, "," },
			        { token_kind::left_bracket, "[" },
			        { token_kind::identifier, "ptr" },
			        { token_kind::right_bracket, "]" }, { token_kind::semicolon, ";" },
			        { token_kind::identifier, "mov.u32" },
			        { token_kind::identifier, "%r2" }, { token_kind::comma, "," },
			        { token_kind::identifier, "%ctaid.x" },
			        { token_kind::semicolon, ";" }, { token_kind::at, "@" },
			        { token_kind::bang, "!" }, { token_kind::identifier, "%p1" },
			        { token_kind::identifier, "bra" },
			        { token_kind::identifier, "$done" }, { token_kind::semicolon, ";" },
			        { token_kind::identifier, "$done" }, { token_kind::colon, ":" },
			        { token_kind::identifier, "ret" }, { token_kind::semicolon, ";" },
			        { token_kind::right_brace, "}" } } );
		}

		TEST( Lexer, KeepsDoubleColonSubQualifiersInsideDottedTokensOnly )
		{
			expect_tokens( "ld.shared::cta.u32 %r,[s];ld.global.L2::cache_hint.u32 "
			               "%r,[a];$done::x;ld.global.L2::256B.b32;ld.shared::",
			    { { token_kind::identifier, "ld.shared::cta.u32" },
			        { token_kind::identifier, "%r" }, { token_kind::comma, "," },
			        { token_kind::left_bracket, "[" }, { token_kind::identifier, "s" },
			        { token_kind::right_bracket, "]" }, { token_kind::semicolon, ";" },
			        { token_kind::identifier, "ld.global.L2::cache_hint.u32" },
			        { token_kind::identifier, "%r" }, { token_kind::comma, "," },
			        { token_kind::left_bracket, "[" }, { token_kind::identifier, "a" },
			        { token_kind::right_bracket, "]" }, { token_kind::semicolon, ";" },
			        { token_kind::identifier, "$done" }, { token_kind::colon, ":" },
			        { token_kind::colon, ":" }, { token_kind::identifier, "x" },
			        { token_kind::semicolon, ";" },
			        { token_kind::identifier, "ld.global.L2::256B.b32" },
			        { token_kind::semicolon, ";" },
			        { token_kind::identifier, "ld.shared" }, { token_kind::colon, ":" },
			        { token_kind::colon, ":" } } );
		}

		TEST( Lexer, PreservesIntegerSpellingsAndSeparatesSignsAndVersionDots )
		{
			expect_tokens( "9.10 9.1 +42 -0xFE 0Xab12 18446744073709551615U 0xFFU 0007",
			    { { token_kind::integer, "9" }, { token_kind::dot, "." },
			        { token_kind::integer, "10" }, { token_kind::integer, "9" },
			        { token_kind::dot, "." }, { token_kind::integer, "1" },
			        { token_kind::plus, "+" }, { token_kind::integer, "42" },
			        { token_kind::minus, "-" }, { token_kind::integer, "0xFE" },
			        { token_kind::integer, "0Xab12" },
			        { token_kind::integer, "18446744073709551615U" },
			        { token_kind::integer, "0xFFU" },
			        { token_kind::integer, "0007" } } );
		}

		TEST( Lexer, PeekRetainsTheNextTokenAndItsLogicalOffset )
		{
			constexpr std::string_view text = " \t.reg %r<2>";
			lexer input( text );
			EXPECT_EQ( input.source().data(), text.data() );
			EXPECT_EQ( input.source(), text );
			EXPECT_EQ( input.offset(), 0u );
			const auto first = input.peek();
			ASSERT_TRUE( first );
			EXPECT_EQ( first->text, ".reg" );
			EXPECT_EQ( input.offset(), text.find( ".reg" ) );
			const auto second = input.peek();
			ASSERT_TRUE( second );
			EXPECT_EQ( second->text.data(), first->text.data() );
			EXPECT_EQ( second->span.offset, first->span.offset );
			const auto consumed = input.next();
			ASSERT_TRUE( consumed );
			EXPECT_EQ( consumed->text, ".reg" );
			EXPECT_EQ( input.offset(), text.find( ".reg" ) + 4 );
			const auto following = input.next();
			ASSERT_TRUE( following );
			EXPECT_EQ( following->text, "%r" );
		}

		TEST( Lexer, SkipsClassicWhitespaceAndCommentsBetweenAdjacentTokens )
		{
			expect_tokens(
			    " \t\f\v\r\n// line\r.reg/* block */.b32// second\n%r/*c*/<2>;",
			    { { token_kind::identifier, ".reg" },
			        { token_kind::identifier, ".b32" },
			        { token_kind::identifier, "%r" }, { token_kind::less, "<" },
			        { token_kind::integer, "2" }, { token_kind::greater, ">" },
			        { token_kind::semicolon, ";" } } );
			expect_tokens( "// final line", {} );
			expect_tokens( "/* closed */", {} );
			expect_tokens( "", {} );
		}

		TEST( Lexer, RejectsMalformedIntegerSpellingsAtTheirWholeToken )
		{
			for ( const std::string_view spelling : { "0x", "0X", "0xG", "0xU", "0x1G",
			          "123abc", "12u", "1UU", "1e2", "0b11", "7_name", "9$" } )
			{
				SCOPED_TRACE( spelling );
				const std::string text = " \t" + std::string( spelling ) + ";";
				lexer input( text );
				const auto value = input.next();
				ASSERT_FALSE( value );
				EXPECT_EQ( value.error().message, "malformed integer literal" );
				EXPECT_EQ( value.error().span.offset, 2u );
				EXPECT_EQ( value.error().span.length, spelling.size() );
			}
		}

		TEST( Lexer, LexesFloatingLiteralsSinksAndPipesOnlyInModuleBodies )
		{
			expect_tokens(
			    "0f3F800000 0F7fc00001 0d3FF0000000000000 0Dffffffffffffffff "
			    "1.5 9.10 1. .5 1e10 2E-3 7.25e+2 0.0 0007.5 -1.5 _ %p|_ _x x_",
			    { { token_kind::floating, "0f3F800000" },
			        { token_kind::floating, "0F7fc00001" },
			        { token_kind::floating, "0d3FF0000000000000" },
			        { token_kind::floating, "0Dffffffffffffffff" },
			        { token_kind::floating, "1.5" }, { token_kind::floating, "9.10" },
			        { token_kind::floating, "1." }, { token_kind::floating, ".5" },
			        { token_kind::floating, "1e10" }, { token_kind::floating, "2E-3" },
			        { token_kind::floating, "7.25e+2" },
			        { token_kind::floating, "0.0" }, { token_kind::floating, "0007.5" },
			        { token_kind::minus, "-" }, { token_kind::floating, "1.5" },
			        { token_kind::sink, "_" }, { token_kind::identifier, "%p" },
			        { token_kind::pipe, "|" }, { token_kind::sink, "_" },
			        { token_kind::identifier, "_x" },
			        { token_kind::identifier, "x_" } },
			    true );
			expect_tokens( "42 0x2AU 18446744073709551615U .reg .b32",
			    { { token_kind::integer, "42" }, { token_kind::integer, "0x2AU" },
			        { token_kind::integer, "18446744073709551615U" },
			        { token_kind::identifier, ".reg" },
			        { token_kind::identifier, ".b32" } },
			    true );
			lexer header( "_" );
			const auto sink = header.next();
			ASSERT_FALSE( sink );
			EXPECT_EQ( sink.error().message, "expected identifier after prefix" );
			lexer hexadecimal( "0f3F800000" );
			const auto single = hexadecimal.next();
			ASSERT_FALSE( single );
			EXPECT_EQ( single.error().message, "malformed integer literal" );
			EXPECT_EQ( single.error().span.length, 10u );
		}

		TEST( Lexer, RejectsMalformedFloatingLiteralsAtTheirWholeTokenInModuleBodies )
		{
			for ( const std::string_view spelling : { "0f3F80000", "0f3F8000000", "0fZ",
			          "0f", "0d3FF000000000000", "0d3FF00000000000000", "0f3F800000U",
			          "1e", "1e+", "2.E-", "1.5f", "1.5U", "1e5x", ".5_", "3.0$" } )
			{
				SCOPED_TRACE( spelling );
				const std::string text = " \t" + std::string( spelling ) + ";";
				lexer input( text );
				input.begin_module_body();
				const auto value = input.next();
				ASSERT_FALSE( value );
				EXPECT_EQ(
				    value.error().message, "malformed floating-point literal" );
				EXPECT_EQ( value.error().span.offset, 2u );
				EXPECT_EQ( value.error().span.length, spelling.size() );
			}
			for ( const std::string_view spelling : { "0x", "0xG", "123abc", "12u",
			          "1UU", "0b", "0B2", "0b10U0", "08", "019U", "7_name", "9$" } )
			{
				SCOPED_TRACE( spelling );
				const std::string text = " \t" + std::string( spelling ) + ";";
				lexer input( text );
				input.begin_module_body();
				const auto value = input.next();
				ASSERT_FALSE( value );
				EXPECT_EQ( value.error().message, "malformed integer literal" );
				EXPECT_EQ( value.error().span.offset, 2u );
				EXPECT_EQ( value.error().span.length, spelling.size() );
			}
			lexer input( "$" );
			input.begin_module_body();
			const auto prefix = input.next();
			ASSERT_FALSE( prefix );
			EXPECT_EQ( prefix.error().message, "expected identifier after prefix" );
		}

		TEST( Lexer, SeparatesExponentSignsFromOperatorsAndRadixPrefixes )
		{
			expect_tokens( "08.5e-2+0D3ff0000000000000>=.5?0b11U:077U",
			    { { token_kind::floating, "08.5e-2" }, { token_kind::plus, "+" },
			        { token_kind::floating, "0D3ff0000000000000" },
			        { token_kind::greater_equal, ">=" }, { token_kind::floating, ".5" },
			        { token_kind::question, "?" }, { token_kind::integer, "0b11U" },
			        { token_kind::colon, ":" }, { token_kind::integer, "077U" } },
			    true );
			expect_tokens( "08.5",
			    { { token_kind::integer, "08" }, { token_kind::dot, "." },
			        { token_kind::integer, "5" } } );
		}

		TEST( Lexer, RescansAPeekedHeaderTokenWhenTheModuleBodyBegins )
		{
			lexer input( "  1.5e3 _" );
			const auto peeked = input.peek();
			ASSERT_TRUE( peeked );
			EXPECT_EQ( peeked->kind, token_kind::integer );
			EXPECT_EQ( peeked->text, "1" );
			input.begin_module_body();
			EXPECT_EQ( input.offset(), 2u );
			const auto rescanned = input.next();
			ASSERT_TRUE( rescanned ) << rescanned.error().message;
			EXPECT_EQ( rescanned->kind, token_kind::floating );
			EXPECT_EQ( rescanned->text, "1.5e3" );
			EXPECT_EQ( rescanned->span.offset, 2u );
			const auto sink = input.next();
			ASSERT_TRUE( sink ) << sink.error().message;
			EXPECT_EQ( sink->kind, token_kind::sink );
		}

		TEST( Lexer, SeparatesBodyExpressionOperatorsFromCommentsAndRegisterNames )
		{
			expect_tokens(
			    "0U 0B11U 077 %3 %r<2> %p|%q << >> <= >= == != && || ~ ^ & ? "
			    "8/ /*a*/2 % (3*4)// tail\n:",
			    { { token_kind::integer, "0U" }, { token_kind::integer, "0B11U" },
			        { token_kind::integer, "077" }, { token_kind::identifier, "%3" },
			        { token_kind::identifier, "%r" }, { token_kind::less, "<" },
			        { token_kind::integer, "2" }, { token_kind::greater, ">" },
			        { token_kind::identifier, "%p" }, { token_kind::pipe, "|" },
			        { token_kind::identifier, "%q" }, { token_kind::shift_left, "<<" },
			        { token_kind::shift_right, ">>" }, { token_kind::less_equal, "<=" },
			        { token_kind::greater_equal, ">=" },
			        { token_kind::equal_equal, "==" }, { token_kind::not_equal, "!=" },
			        { token_kind::logical_and, "&&" }, { token_kind::logical_or, "||" },
			        { token_kind::tilde, "~" }, { token_kind::caret, "^" },
			        { token_kind::ampersand, "&" }, { token_kind::question, "?" },
			        { token_kind::integer, "8" }, { token_kind::slash, "/" },
			        { token_kind::integer, "2" }, { token_kind::percent, "%" },
			        { token_kind::left_paren, "(" }, { token_kind::integer, "3" },
			        { token_kind::star, "*" }, { token_kind::integer, "4" },
			        { token_kind::right_paren, ")" }, { token_kind::colon, ":" } },
			    true );
		}

		TEST( Lexer, KeepsFailuresStickyAcrossPeekAndNext )
		{
			for ( const std::string_view text :
			    { "0xZ rest", "/* unfinished", "#bad", "%" } )
			{
				SCOPED_TRACE( text );
				lexer input( text );
				const auto first = input.peek();
				ASSERT_FALSE( first );
				const auto second = input.next();
				ASSERT_FALSE( second );
				EXPECT_EQ( second.error().message, first.error().message );
				EXPECT_EQ( second.error().span.offset, first.error().span.offset );
				EXPECT_EQ( second.error().span.length, first.error().span.length );
				const auto third = input.peek();
				ASSERT_FALSE( third );
				EXPECT_EQ( third.error().span.length, first.error().span.length );
				EXPECT_EQ( input.offset(), first.error().span.offset );
			}
		}

		TEST( Lexer, ReportsUnterminatedCommentAtItsOpening )
		{
			constexpr std::string_view text = "ret; /* missing\r\nclose";
			lexer input( text );
			ASSERT_TRUE( input.next() );
			ASSERT_TRUE( input.next() );
			const auto value = input.next();
			ASSERT_FALSE( value );
			EXPECT_EQ( value.error().message, "unterminated block comment" );
			EXPECT_EQ( value.error().span.offset, text.find( "/*" ) );
			EXPECT_EQ( value.error().span.length, text.size() - text.find( "/*" ) );
		}

		TEST( Lexer, LexesEscapedStringLiteralsOnlyInModuleBodies )
		{
			expect_tokens( R"(.file 1 "C:\\dir\"x\".cu";.pragma "nounroll")",
			    { { token_kind::identifier, ".file" }, { token_kind::integer, "1" },
			        { token_kind::string, R"("C:\\dir\"x\".cu")" },
			        { token_kind::semicolon, ";" },
			        { token_kind::identifier, ".pragma" },
			        { token_kind::string, R"("nounroll")" } },
			    true );
			for ( const std::string_view text :
			    { std::string_view( "\"open" ), std::string_view( "\"line\nbreak\"" ),
			        std::string_view( "\"escaped\\\"" ) } )
			{
				SCOPED_TRACE( text );
				lexer input( text );
				input.begin_module_body();
				const auto value = input.next();
				ASSERT_FALSE( value );
				EXPECT_EQ( value.error().message, "unterminated string literal" );
				EXPECT_EQ( value.error().span.offset, 0u );
				EXPECT_EQ( value.error().span.length,
				    std::min( text.find( '\n' ), text.size() ) );
			}
		}

		TEST( Lexer, SkipsRawIntermediateTextOnlyToAStandaloneTerminator )
		{
			constexpr std::string_view text
			    = ".source_begin \t\r\n#\xff `\" /* } {{{\r\n// .source_end\r\n// "
			      ".source_begin\n"
			      ".source_end_suffix\nx .source_end\n.source_end } }\n\t.source_end "
			      "\t\r\n} ret;";
			lexer input( text );
			input.begin_module_body();
			const auto opening = input.next();
			ASSERT_TRUE( opening );
			input.skip_intermediate_source( opening->span );
			const auto close = input.peek();
			ASSERT_TRUE( close ) << close.error().message;
			EXPECT_EQ( close->kind, token_kind::right_brace );
			EXPECT_EQ( close->span.offset, text.rfind( '}' ) );
			ASSERT_TRUE( input.next() );
			const auto instruction = input.next();
			ASSERT_TRUE( instruction );
			EXPECT_EQ( instruction->text, "ret" );
		}

		TEST( Lexer, ReportsMissingIntermediateTerminatorAtOpening )
		{
			for ( const std::string_view text :
			    { "  .source_begin\n#unclosed", "  .source_begin\n.source_end } }",
			        "  .source_begin\n.sourceFileName: "
			        "2\n.source_begin\n.source_end" } )
			{
				lexer input( text );
				input.begin_module_body();
				const auto opening = input.next();
				ASSERT_TRUE( opening );
				input.skip_intermediate_source( opening->span );
				const auto result = input.peek();
				ASSERT_FALSE( result );
				EXPECT_EQ( result.error().message, "unterminated .source_begin" );
				EXPECT_EQ( result.error().span.offset, 2u );
				EXPECT_EQ( result.error().span.length, opening->span.length );
				EXPECT_FALSE( input.next() );
			}
		}

		TEST( Lexer, RejectsUnsupportedCharactersIncludingHighBytesAndNul )
		{
			for ( const char ch : { '/', '*', '&', '#', '"', '\0' } )
			{
				const std::string text( 1, ch );
				lexer input( text );
				const auto value = input.next();
				ASSERT_FALSE( value );
				EXPECT_EQ( value.error().message, "unsupported character" );
				EXPECT_EQ( value.error().span.offset, 0u );
				EXPECT_EQ( value.error().span.length, 1u );
			}
			for ( unsigned byte = 0x80; byte <= 0xff; ++byte )
			{
				SCOPED_TRACE( byte );
				const std::string text
				    = ".reg " + std::string( 1, static_cast<char>( byte ) );
				lexer input( text );
				ASSERT_TRUE( input.next() );
				const auto value = input.next();
				ASSERT_FALSE( value );
				EXPECT_EQ( value.error().message, "unsupported character" );
				EXPECT_EQ( value.error().span.offset, 5u );
				EXPECT_EQ( value.error().span.length, 1u );
			}
		}

		TEST( Lexer, AllowsUninterpretedBytesInsideComments )
		{
			const std::string text = "/*" + std::string( 1, static_cast<char>( 0xff ) )
			    + "*/ret;//" + std::string( 1, static_cast<char>( 0x80 ) );
			expect_tokens( text,
			    { { token_kind::identifier, "ret" }, { token_kind::semicolon, ";" } } );
		}

		TEST( Lexer, LexesTheEntireNvccFixture )
		{
			const auto path
			    = std::filesystem::path( KERNELDEC_FIXTURE_DIR ) / "vector_add_u32.ptx";
			std::ifstream input( path, std::ios::binary );
			ASSERT_TRUE( input.is_open() ) << path;
			const std::string text{ std::istreambuf_iterator<char>( input ),
			    std::istreambuf_iterator<char>() };
			ASSERT_FALSE( input.bad() );
			lexer tokens( text );
			bool saw_entry{};
			bool saw_register_bank{};
			bool saw_special_register{};
			bool saw_label{};
			for ( ;; )
			{
				const auto value = tokens.next();
				ASSERT_TRUE( value ) << value.error().message;
				if ( value->kind == token_kind::end )
				{
					EXPECT_EQ( value->span.offset, text.size() );
					break;
				}
				if ( value->text == ".entry" )
				{
					EXPECT_EQ( value->kind, token_kind::identifier );
					saw_entry = true;
				}
				if ( value->text == "%rd" )
				{
					const auto next = tokens.peek();
					ASSERT_TRUE( next );
					EXPECT_EQ( next->kind, token_kind::less );
					saw_register_bank = true;
				}
				if ( value->text == "%ctaid.x" )
				{
					EXPECT_EQ( value->kind, token_kind::identifier );
					saw_special_register = true;
				}
				if ( value->text == "$L__BB0_2" )
				{
					const auto next = tokens.peek();
					ASSERT_TRUE( next );
					saw_label |= next->kind == token_kind::colon;
				}
			}
			EXPECT_TRUE( saw_entry );
			EXPECT_TRUE( saw_register_bank );
			EXPECT_TRUE( saw_special_register );
			EXPECT_TRUE( saw_label );
		}
	}
}
