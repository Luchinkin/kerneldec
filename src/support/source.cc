#include <kerneldec/support/source.hh>

#include <cassert>

namespace kerneldec
{
	source_location locate( std::string_view text, std::size_t offset ) noexcept
	{
		assert( offset <= text.size() );
		source_location result{ 1, 1 };
		for ( std::size_t i = 0; i < offset; ++i )
		{
			if ( text[ i ] == '\r' )
			{
				++result.line;
				result.column = 1;
			}
			else if ( text[ i ] == '\n' )
			{
				if ( i == 0 || text[ i - 1 ] != '\r' )
				{
					++result.line;
					result.column = 1;
				}
			}
			else
			{
				++result.column;
			}
		}
		return result;
	}
}
