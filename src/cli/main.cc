#include "command.hh"
#include "io.hh"

#include <cstddef>
#include <iostream>
#include <span>

#ifdef _WIN32
#include <cstdio>
#include <fcntl.h>
#include <io.h>
#endif

int main( int argc, char** argv )
{
#ifdef _WIN32
	if ( _setmode( _fileno( stdout ), _O_BINARY ) == -1 )
	{
		kerneldec::cli::report( std::cerr, "stdout", "cannot enable binary output" );
		return 1;
	}
#endif

	return kerneldec::cli::run(
	    std::span<const char* const>{ argv + 1, static_cast<std::size_t>( argc - 1 ) },
	    std::cout, std::cerr );
}
