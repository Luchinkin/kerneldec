#include <kerneldec/ptx/module_header.hh>

#include "ptx/header_parser.hh"
#include "ptx/lexer.hh"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <string_view>

namespace kerneldec::ptx
{
	namespace
	{
		void expect_error( std::string_view text, std::size_t offset, std::size_t length,
		    std::string_view message )
		{
			const auto parsed = parse_module_header( text );
			ASSERT_FALSE( parsed );
			EXPECT_EQ( parsed.error().span.offset, offset );
			EXPECT_EQ( parsed.error().span.length, length );
			EXPECT_EQ( parsed.error().message, message );
		}

		void expect_span(
		    std::string_view source, source_span span, std::string_view value )
		{
			EXPECT_EQ( span.offset, source.find( value ) );
			EXPECT_EQ( span.length, value.size() );
			EXPECT_EQ( source.substr( span.offset, span.length ), value );
		}

		TEST( ModuleHeader, ReadsMetadataAndBothExplicitAddressWidths )
		{
			for ( const unsigned width : { 32u, 64u } )
			{
				const std::string text
				    = ".version 9.5\n.target sm_80\n.address_size "
				    + std::to_string( width );
				const auto parsed = parse_module_header( text );
				ASSERT_TRUE( parsed ) << parsed.error().message;
				EXPECT_EQ( parsed->version_major, 9u );
				EXPECT_EQ( parsed->version_minor, 5u );
				EXPECT_EQ( parsed->target, "sm_80" );
				EXPECT_TRUE( parsed->target_options.empty() );
				EXPECT_EQ( parsed->address_size, width );
				ASSERT_TRUE( parsed->address_size_span );
				expect_span(
				    text, *parsed->address_size_span, std::to_string( width ) );
				expect_span( text, parsed->span, text );
			}
		}

		TEST( ModuleHeader, DefaultsAddressWidthAtEofAfterTargetOrOptions )
		{
			for ( const std::string_view suffix :
			    { "", ",debug", ",debug,future_option" } )
			{
				const std::string header
				    = ".version 9.5\r\n.target sm_80" + std::string( suffix );
				const std::string text = header + "\r\n// trailing comment\r\n";
				lexer input( text );
				const auto parsed = parse_module_header( input );
				ASSERT_TRUE( parsed ) << parsed.error().message;
				EXPECT_EQ( parsed->address_size, 32u );
				EXPECT_FALSE( parsed->address_size_span );
				expect_span( text, parsed->span, header );
				const auto next = input.next();
				ASSERT_TRUE( next );
				EXPECT_EQ( next->kind, token_kind::end );
				EXPECT_EQ( next->span.offset, text.size() );
			}
		}

		TEST( ModuleHeader, LeavesFirstBodyTokenAvailableWithOrWithoutAddressDirective )
		{
			for ( const std::string_view width : { "", " .address_size 64" } )
			{
				const std::string header
				    = ".version 9.5 .target sm_80,debug" + std::string( width );
				const std::string text
				    = header + "\n.visible .entry kernel() { #invalid body";
				lexer input( text );
				const auto parsed = parse_module_header( input );
				ASSERT_TRUE( parsed ) << parsed.error().message;
				EXPECT_EQ( parsed->address_size, width.empty() ? 32u : 64u );
				expect_span( text, parsed->span, header );
				const auto peeked = input.peek();
				ASSERT_TRUE( peeked );
				EXPECT_EQ( peeked->text, ".visible" );
				const auto next = input.next();
				ASSERT_TRUE( next );
				EXPECT_EQ( next->text, ".visible" );
				EXPECT_EQ( next->span.offset, text.find( ".visible" ) );
				const auto entry = input.next();
				ASSERT_TRUE( entry );
				EXPECT_EQ( entry->text, ".entry" );
			}
		}

		TEST( ModuleHeader, LeavesNonDirectiveBodyTokensUnvalidated )
		{
			for ( const std::string_view body : { "debug", "{", "17", ".entry" } )
			{
				const std::string text
				    = ".version 9.5 .target sm_80 " + std::string( body );
				lexer input( text );
				const auto parsed = parse_module_header( input );
				ASSERT_TRUE( parsed ) << parsed.error().message;
				EXPECT_EQ( parsed->address_size, 32u );
				const auto next = input.next();
				ASSERT_TRUE( next );
				EXPECT_EQ( next->text, body );
			}
		}

		TEST( ModuleHeader, StopsImmediatelyAfterExplicitWidthWithoutLexingBody )
		{
			for ( const std::string_view body :
			    { "\n/* unterminated body", " #invalid", "\xff" } )
			{
				const std::string header
				    = ".version 9.5 .target sm_80 .address_size 64";
				const std::string text = header + std::string( body );
				lexer input( text );
				const auto parsed = parse_module_header( input );
				ASSERT_TRUE( parsed ) << parsed.error().message;
				EXPECT_EQ( input.offset(), header.size() );
				expect_span( text, parsed->span, header );
				const auto next = input.next();
				ASSERT_FALSE( next );
			}
		}

		TEST( ModuleHeader, PreservesValueOptionAndHeaderSpansAcrossComments )
		{
			constexpr std::string_view header
			    = ".version/*v*/9/*a*/./*b*/10\n.target "
			      "sm_90a,debug,/*o*/texmode_independent\n.address_size/*w*/64";
			const std::string text
			    = "// prefix\n \t" + std::string( header ) + "\n// suffix\n.visible";
			const auto parsed = parse_module_header( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			EXPECT_EQ( parsed->version_major, 9u );
			EXPECT_EQ( parsed->version_minor, 10u );
			EXPECT_EQ( parsed->target, "sm_90a" );
			EXPECT_EQ( parsed->address_size, 64u );
			expect_span( text, parsed->span, header );
			expect_span( text, parsed->version_span, "9/*a*/./*b*/10" );
			expect_span( text, parsed->target_span, "sm_90a" );
			ASSERT_TRUE( parsed->address_size_span );
			expect_span( text, *parsed->address_size_span, "64" );
			ASSERT_EQ( parsed->target_options.size(), 2u );
			EXPECT_EQ( parsed->target_options[ 0 ].name, "debug" );
			expect_span( text, parsed->target_options[ 0 ].span, "debug" );
			EXPECT_EQ( parsed->target_options[ 1 ].name, "texmode_independent" );
			expect_span(
			    text, parsed->target_options[ 1 ].span, "texmode_independent" );
		}

		TEST( ModuleHeader, DistinguishesIntegerVersionComponents )
		{
			for ( const unsigned minor : { 1u, 10u } )
			{
				const std::string version = "9." + std::to_string( minor );
				const std::string text = ".version " + version + " .target sm_80";
				const auto parsed = parse_module_header( text );
				ASSERT_TRUE( parsed ) << parsed.error().message;
				EXPECT_EQ( parsed->version_minor, minor );
				expect_span( text, parsed->version_span, version );
			}
		}

		TEST( ModuleHeader, SkipsClassicWhitespaceAndCommentsBetweenTokens )
		{
			constexpr std::string_view text
			    = " \t\f\v\r\n// generated\r.version/*version*/9 . 5\n"
			      "/* target */.target// target value\r\nsm_90a/* option */, debug,/* "
			      "separator */_future\n.address_size/* width */64";
			const auto parsed = parse_module_header( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			EXPECT_EQ( parsed->version_major, 9u );
			EXPECT_EQ( parsed->version_minor, 5u );
			EXPECT_EQ( parsed->target, "sm_90a" );
			ASSERT_EQ( parsed->target_options.size(), 2u );
			EXPECT_EQ( parsed->target_options[ 0 ].name, "debug" );
			EXPECT_EQ( parsed->target_options[ 1 ].name, "_future" );
		}

		TEST( ModuleHeader, InspectsFutureVersionsTargetsAndUninterpretedOptions )
		{
			const auto maximum = std::numeric_limits<unsigned>::max();
			for ( const std::string_view target : { "sm_1", "sm_90a", "sm_100f",
			          "sm_999999999999999999999999", "compute_80", "compute_90a",
			          "compute_100f", "compute_999999999999999999999999" } )
			{
				const std::string text = ".version " + std::to_string( maximum )
				    + ".456 .target " + std::string( target )
				    + ",a,$future,%future,_1,a$b";
				const auto parsed = parse_module_header( text );
				ASSERT_TRUE( parsed ) << parsed.error().message;
				EXPECT_EQ( parsed->version_major, maximum );
				EXPECT_EQ( parsed->version_minor, 456u );
				EXPECT_EQ( parsed->target, target );
				expect_span( text, parsed->target_span, target );
				ASSERT_EQ( parsed->target_options.size(), 5u );
				EXPECT_EQ( parsed->target_options[ 0 ].name, "a" );
				EXPECT_EQ( parsed->target_options[ 1 ].name, "$future" );
				EXPECT_EQ( parsed->target_options[ 2 ].name, "%future" );
				EXPECT_EQ( parsed->target_options[ 3 ].name, "_1" );
				EXPECT_EQ( parsed->target_options[ 4 ].name, "a$b" );
			}
		}

		TEST(
		    ModuleHeader, CombinesConsecutiveTargetDirectivesWithLastArchitectureApplying )
		{
			constexpr std::string_view text
			    = ".version 9.5\n.target sm_80, texmode_unified\n.target debug, "
			      "sm_120a, sm_120\n.target texmode_independent\n.address_size 64\n";
			const auto parsed = parse_module_header( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			EXPECT_EQ( parsed->target, "sm_120" );
			EXPECT_EQ( parsed->target_span.offset, text.rfind( "sm_120" ) );
			EXPECT_EQ( parsed->target_span.length, 6u );
			ASSERT_EQ( parsed->architectures.size(), 3u );
			EXPECT_EQ( parsed->architectures[ 0 ].name, "sm_80" );
			EXPECT_EQ( parsed->architectures[ 1 ].name, "sm_120a" );
			EXPECT_EQ( parsed->architectures[ 2 ].name, "sm_120" );
			ASSERT_EQ( parsed->target_options.size(), 3u );
			EXPECT_EQ( parsed->target_options[ 0 ].name, "texmode_unified" );
			EXPECT_EQ( parsed->target_options[ 1 ].name, "debug" );
			EXPECT_EQ( parsed->target_options[ 2 ].name, "texmode_independent" );
			EXPECT_EQ( parsed->address_size, 64u );
			expect_error( ".version 9.5 .target sm_80 .target", 34, 0,
			    "expected target option identifier" );
		}

		TEST( ModuleHeader, ReturnedMetadataOwnsItsStrings )
		{
			std::string text = ".version 9.5 .target sm_100f,debug .address_size 64";
			const auto parsed = parse_module_header( text );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			text.assign( text.size(), 'x' );
			EXPECT_EQ( parsed->target, "sm_100f" );
			ASSERT_EQ( parsed->target_options.size(), 1u );
			EXPECT_EQ( parsed->target_options.front().name, "debug" );
		}

		TEST( ModuleHeader, RequiresLeadingDirectivesInOrder )
		{
			expect_error( ".target sm_80", 0, 7, "expected '.version'" );
			constexpr std::string_view text = ".version 9.5 .address_size 64";
			expect_error(
			    text, text.find( ".address_size" ), 13, "expected '.target'" );
		}

		TEST( ModuleHeader, ReportsTruncatedRequiredFieldsAtEof )
		{
			expect_error( "", 0, 0, "expected '.version'" );
			expect_error( ".version", 8, 0, "expected unsigned decimal integer" );
			expect_error(
			    ".version 9", 10, 0, "expected '.' between version components" );
			expect_error( ".version 9.", 11, 0, "expected unsigned decimal integer" );
			expect_error( ".version 9.5", 12, 0, "expected '.target'" );
			constexpr std::string_view target = ".version 9.5 .target";
			expect_error( target, target.size(), 0,
			    "expected target 'sm_<digits>[a|f]' or 'compute_<digits>[a|f]'" );
			constexpr std::string_view option = ".version 9.5 .target sm_80,";
			expect_error(
			    option, option.size(), 0, "expected target option identifier" );
			constexpr std::string_view width
			    = ".version 9.5 .target sm_80 .address_size";
			expect_error( width, width.size(), 0, "expected unsigned decimal integer" );
		}

		TEST( ModuleHeader, ReportsMalformedVersionTokensRatherThanWhitespaceChunks )
		{
			expect_error( ".version .5 .target sm_80", 9, 1,
			    "expected unsigned decimal integer" );
			expect_error( ".version 9..5 .target sm_80", 11, 1,
			    "expected unsigned decimal integer" );
			expect_error( ".version 9.5.1 .target sm_80", 12, 1, "expected '.target'" );
			expect_error( ".version 9 .target sm_80", 11, 7,
			    "expected '.' between version components" );
			for ( const std::string_view component : { "+9", "-9", "0x9", "9U" } )
			{
				const auto length
				    = component.front() == '+' || component.front() == '-'
				    ? 1u
				    : component.size();
				expect_error(
				    ".version " + std::string( component ) + ".5 .target sm_80", 9,
				    length, "expected unsigned decimal integer" );
				expect_error(
				    ".version 9." + std::string( component ) + " .target sm_80", 11,
				    length, "expected unsigned decimal integer" );
			}
			expect_error(
			    ".version 9x.5 .target sm_80", 9, 2, "malformed integer literal" );
			expect_error(
			    ".version 9.5x .target sm_80", 11, 2, "malformed integer literal" );
		}

		TEST( ModuleHeader, RejectsOverflowWithoutWrapping )
		{
			const auto overflow
			    = std::to_string( std::numeric_limits<unsigned>::max() ) + "0";
			expect_error( ".version " + overflow + ".5 .target sm_80", 9,
			    overflow.size(), "unsigned decimal integer is out of range" );
			expect_error( ".version 9." + overflow + " .target sm_80", 11,
			    overflow.size(), "unsigned decimal integer is out of range" );
			const std::string prefix = ".version 9.5 .target sm_80 .address_size ";
			expect_error( prefix + overflow, prefix.size(), overflow.size(),
			    "unsigned decimal integer is out of range" );
		}

		TEST( ModuleHeader, RejectsMalformedTargetTokens )
		{
			const std::string prefix = ".version 9.5 .target ";
			for ( const std::string_view target : { "sm_", "sm_a", "sm_90b", "sm_90af",
			          "SM_80", "sm_8.0", "compute_", "compute_a", "COMPUTE_80",
			          "compute_90b", "compute_90af", "compute_8.0" } )
			{
				expect_error( prefix + std::string( target ), prefix.size(),
				    target.size(),
				    "expected target 'sm_<digits>[a|f]' or "
				    "'compute_<digits>[a|f]'" );
			}
			expect_error( prefix + "sm_-80", prefix.size(), 3,
			    "expected target 'sm_<digits>[a|f]' or 'compute_<digits>[a|f]'" );
			expect_error( prefix + "compute_-80", prefix.size(), 8,
			    "expected target 'sm_<digits>[a|f]' or 'compute_<digits>[a|f]'" );
		}

		TEST( ModuleHeader, CommaCommitsToARequiredPlainOptionIdentifier )
		{
			const std::string prefix = ".version 9.5 .target sm_80,";
			for ( const std::string_view option :
			    { ",", ".address_size", "debug.mode", "7" } )
			{
				expect_error( prefix + std::string( option ), prefix.size(),
				    option.size(), "expected target option identifier" );
			}
			expect_error(
			    prefix + "7debug", prefix.size(), 6, "malformed integer literal" );
			for ( const std::string_view option : { "_", "$", "%" } )
			{
				expect_error( prefix + std::string( option ), prefix.size(), 1,
				    "expected identifier after prefix" );
			}
		}

		TEST( ModuleHeader, RejectsInvalidExplicitWidths )
		{
			const std::string prefix = ".version 9.5 .target sm_80 .address_size ";
			for ( const std::string_view width : { "+64", "-64", "0x40", "64U" } )
			{
				const auto length = width.front() == '+' || width.front() == '-'
				    ? 1u
				    : width.size();
				expect_error( prefix + std::string( width ), prefix.size(), length,
				    "expected unsigned decimal integer" );
			}
			expect_error(
			    prefix + "64junk", prefix.size(), 6, "malformed integer literal" );
			expect_error( prefix + "64.0", prefix.size() + 2, 1,
			    "address size cannot be a decimal fraction" );
			for ( const std::string_view width : { "0", "16", "128" } )
			{
				expect_error( prefix + std::string( width ), prefix.size(),
				    width.size(), "address size must be 32 or 64" );
			}
		}

		TEST( ModuleHeader, PropagatesCommentsEncounteredWhileFindingHeaderTokens )
		{
			for ( const std::string_view prefix :
			    { "", ".version ", ".version 9.5 ", ".version 9.5 .target ",
			        ".version 9.5 .target sm_80 ", ".version 9.5 .target sm_80, ",
			        ".version 9.5 .target sm_80,debug ",
			        ".version 9.5 .target sm_80 .address_size " } )
			{
				constexpr std::string_view comment = "/* unfinished\r\ncomment";
				const std::string text
				    = std::string( prefix ) + std::string( comment );
				expect_error( text, prefix.size(), comment.size(),
				    "unterminated block comment" );
			}
		}

		TEST( ModuleHeader, PreservesOptionalLookaheadFailureForTheModuleParser )
		{
			for ( const std::string_view suffix : { "#bad", "0xZ", "/* unterminated" } )
			{
				const std::string prefix = ".version 9.5 .target sm_80 ";
				const std::string text = prefix + std::string( suffix );
				lexer input( text );
				const auto parsed = parse_module_header( input );
				ASSERT_FALSE( parsed );
				const auto next = input.next();
				ASSERT_FALSE( next );
				EXPECT_EQ( next.error().span.offset, prefix.size() );
				EXPECT_EQ( next.error().message, parsed.error().message );
				EXPECT_EQ( next.error().span.length, parsed.error().span.length );
			}
		}

		TEST( ModuleHeader, RejectsHighBytesAtTheirActualLexicalLocation )
		{
			for ( const unsigned byte : { 0x80u, 0xa0u, 0xe9u, 0xffu } )
			{
				const std::string character( 1, static_cast<char>( byte ) );
				for ( const std::string_view prefix : { ".version",
				          ".version 9.5 .target ", ".version 9.5 .target sm_80," } )
				{
					expect_error( std::string( prefix ) + character,
					    prefix.size(), 1, "unsupported character" );
				}
			}
		}

		TEST( ModuleHeader, ReadsCheckedInNvccFixtureAndLeavesItsEntry )
		{
			const auto path
			    = std::filesystem::path( KERNELDEC_FIXTURE_DIR ) / "vector_add_u32.ptx";
			std::ifstream input( path, std::ios::binary );
			ASSERT_TRUE( input.is_open() ) << path;
			const std::string text{ std::istreambuf_iterator<char>( input ),
			    std::istreambuf_iterator<char>() };
			ASSERT_FALSE( input.bad() );
			lexer tokens( text );
			const auto parsed = parse_module_header( tokens );
			ASSERT_TRUE( parsed ) << parsed.error().message;
			EXPECT_EQ( parsed->version_major, 9u );
			EXPECT_EQ( parsed->version_minor, 5u );
			EXPECT_EQ( parsed->target, "sm_80" );
			EXPECT_TRUE( parsed->target_options.empty() );
			EXPECT_EQ( parsed->address_size, 64u );
			expect_span( text, parsed->version_span, "9.5" );
			expect_span( text, parsed->target_span, "sm_80" );
			ASSERT_TRUE( parsed->address_size_span );
			expect_span( text, *parsed->address_size_span, "64" );
			const auto next = tokens.next();
			ASSERT_TRUE( next );
			EXPECT_EQ( next->text, ".visible" );
		}
	}
}
