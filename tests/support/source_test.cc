#include <kerneldec/support/source.hh>

#include <gtest/gtest.h>

#include <array>
#include <string_view>

namespace kerneldec
{
	namespace
	{
		TEST( SourceLocation, EmptyInputStartsAtOne )
		{
			const auto location = locate( {}, 0 );
			EXPECT_EQ( location.line, 1u );
			EXPECT_EQ( location.column, 1u );
		}

		TEST( SourceLocation, TracksEveryByteAcrossLfCrLfAndLoneCr )
		{
			constexpr std::string_view text = "ab\nc\r\nde\rf";
			constexpr std::array<source_location, 11> expected{
			    { { 1, 1 }, { 1, 2 }, { 1, 3 }, { 2, 1 }, { 2, 2 }, { 3, 1 }, { 3, 1 },
			        { 3, 2 }, { 3, 3 }, { 4, 1 }, { 4, 2 } } };
			for ( std::size_t offset = 0; offset <= text.size(); ++offset )
			{
				SCOPED_TRACE( offset );
				const auto location = locate( text, offset );
				EXPECT_EQ( location.line, expected[ offset ].line );
				EXPECT_EQ( location.column, expected[ offset ].column );
			}
		}

		TEST( SourceLocation, ColumnsCountBytesNotUnicodeCharacters )
		{
			constexpr std::string_view text = "\xc3\xa9x";
			const auto location = locate( text, text.size() );
			EXPECT_EQ( location.line, 1u );
			EXPECT_EQ( location.column, 4u );
		}

		TEST( SourceLocation, EofAfterNewlineIsFirstColumnOfNextLine )
		{
			for ( const auto text : { std::string_view{ "x\n" },
			          std::string_view{ "x\r" }, std::string_view{ "x\r\n" } } )
			{
				SCOPED_TRACE( text );
				const auto location = locate( text, text.size() );
				EXPECT_EQ( location.line, 2u );
				EXPECT_EQ( location.column, 1u );
			}
		}
	}
}
