#include "cli/command.hh"
#include "cli/io.hh"

#include <gtest/gtest.h>

#include <array>
#include <filesystem>
#include <fstream>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>

namespace
{
	struct command_result
	{
		int exit_code;
		std::string out;
		std::string err;
	};

	command_result invoke( std::span<const char* const> arguments )
	{
		std::ostringstream out;
		std::ostringstream err;
		const auto exit_code = kerneldec::cli::run( arguments, out, err );
		return { exit_code, out.str(), err.str() };
	}

	std::string fixture_path( std::string_view name )
	{
		return ( std::filesystem::path{ KERNELDEC_FIXTURE_DIR } / name ).string();
	}

	class CommandInput : public ::testing::Test
	{
	protected:
		void SetUp() override
		{
			std::error_code error;
			const auto root = std::filesystem::temp_directory_path( error );
			ASSERT_FALSE( error ) << error.message();
			std::random_device random;
			directory = root
			    / ( "kerneldec-cli-" + std::to_string( random() ) + "-"
			        + std::to_string( random() ) );
			owns_directory = std::filesystem::create_directory( directory, error );
			ASSERT_FALSE( error ) << error.message();
			ASSERT_TRUE( owns_directory );
			path = ( directory / "input.ptx" ).string();
		}

		void TearDown() override
		{
			if ( owns_directory )
			{
				std::error_code error;
				std::filesystem::remove_all( directory, error );
				EXPECT_FALSE( error ) << error.message();
			}
		}

		bool write_input( std::string_view source )
		{
			std::ofstream output{ path, std::ios::binary };
			output.write(
			    source.data(), static_cast<std::streamsize>( source.size() ) );
			output.close();
			return static_cast<bool>( output );
		}

		std::filesystem::path directory;
		std::string path;

	private:
		bool owns_directory{};
	};
}

TEST( Command, InspectsNvccFixture )
{
	const auto path = fixture_path( "vector_add_u32.ptx" );
	const std::array arguments{ "inspect", path.c_str() };
	const auto result = invoke( arguments );

	EXPECT_EQ( result.exit_code, 0 );
	EXPECT_EQ( result.out, "PTX version: 9.5\nTarget: sm_80\nAddress size: 64\n" );
	EXPECT_TRUE( result.err.empty() );
}

TEST( Command, DefaultsOmittedAddressSizeAtEndOfFile )
{
	const auto path = fixture_path( "headers/missing_address_size.ptx" );
	const std::array arguments{ "inspect", path.c_str() };
	const auto result = invoke( arguments );

	EXPECT_EQ( result.exit_code, 0 );
	EXPECT_EQ( result.out, "PTX version: 9.5\nTarget: sm_80\nAddress size: 32\n" );
	EXPECT_TRUE( result.err.empty() );
}

TEST_F( CommandInput, ReportsMissingFileWithoutOutput )
{
	for ( const auto* command : { "inspect", "decompile" } )
	{
		SCOPED_TRACE( command );
		const std::array arguments{ command, path.c_str() };
		const auto result = invoke( arguments );

		EXPECT_EQ( result.exit_code, 1 );
		EXPECT_TRUE( result.out.empty() );
		EXPECT_EQ( result.err, path + ": error: cannot open file\n" );
	}
}

TEST( Command, HelpDescribesTheInspectionBoundary )
{
	const std::array arguments{ "--help" };
	const auto result = invoke( arguments );

	EXPECT_EQ( result.exit_code, 0 );
	EXPECT_NE( result.out.find( "kerneldec inspect <file.ptx>" ), std::string::npos );
	EXPECT_NE(
	    result.out.find( "kerneldec decompile [--flat] <file.ptx>" ), std::string::npos );
	EXPECT_NE( result.out.find( "CUDA C++17 on stdout" ), std::string::npos );
	EXPECT_NE( result.out.find( "kernel bodies are not validated" ), std::string::npos );
	EXPECT_TRUE( result.err.empty() );
}

TEST( Command, MissingCommandIsAUsageError )
{
	const auto result = invoke( {} );

	EXPECT_EQ( result.exit_code, 2 );
	EXPECT_TRUE( result.out.empty() );
	EXPECT_NE( result.err.find( "Usage:" ), std::string::npos );
}

TEST( Command, MissingInputIsAUsageError )
{
	for ( const auto* command : { "inspect", "decompile" } )
	{
		SCOPED_TRACE( command );
		const std::array arguments{ command };
		const auto result = invoke( arguments );

		EXPECT_EQ( result.exit_code, 2 );
		EXPECT_TRUE( result.out.empty() );
		EXPECT_NE( result.err.find( "Usage:" ), std::string::npos );
	}
}

TEST( Command, UnknownCommandIsAUsageError )
{
	const std::array arguments{ "unknown", "input.ptx" };
	const auto result = invoke( arguments );

	EXPECT_EQ( result.exit_code, 2 );
	EXPECT_TRUE( result.out.empty() );
	EXPECT_NE( result.err.find( "Usage:" ), std::string::npos );
}

TEST( Command, ExcessArgumentsAreAUsageError )
{
	const auto path = fixture_path( "vector_add_u32.ptx" );
	for ( const auto* command : { "inspect", "decompile" } )
	{
		SCOPED_TRACE( command );
		const std::array arguments{ command, path.c_str(), "unexpected" };
		const auto result = invoke( arguments );

		EXPECT_EQ( result.exit_code, 2 );
		EXPECT_TRUE( result.out.empty() );
		EXPECT_NE( result.err.find( "Usage:" ), std::string::npos );
	}
}

TEST( Command, PreservesTargetOptionsInOutput )
{
	const auto path = fixture_path( "headers/target_options.ptx" );
	const std::array arguments{ "inspect", path.c_str() };
	const auto result = invoke( arguments );

	EXPECT_EQ( result.exit_code, 0 );
	EXPECT_EQ( result.out,
	    "PTX version: 9.5\nTarget: sm_90a, texmode_independent, map_f64_to_f32\nAddress size: "
	    "64\n" );
	EXPECT_TRUE( result.err.empty() );
}

TEST_F( CommandInput, RejectsDirectoryWithoutOutput )
{
	const auto directory_path = directory.string();
	for ( const auto* command : { "inspect", "decompile" } )
	{
		SCOPED_TRACE( command );
		const std::array arguments{ command, directory_path.c_str() };
		const auto result = invoke( arguments );

		EXPECT_EQ( result.exit_code, 1 );
		EXPECT_TRUE( result.out.empty() );
		EXPECT_EQ( result.err, directory_path + ": error: input is not a regular file\n" );
	}
}

TEST_F( CommandInput, ReportsMalformedExplicitAddressSizeWithSourceLocation )
{
	ASSERT_TRUE( write_input( ".version 9.5\n.target sm_80\n.address_size 48\n" ) );
	const std::array arguments{ "inspect", path.c_str() };
	const auto result = invoke( arguments );

	EXPECT_EQ( result.exit_code, 1 );
	EXPECT_TRUE( result.out.empty() );
	EXPECT_TRUE( result.err.starts_with( path + ":3:15: error: " ) ) << result.err;
}

TEST_F( CommandInput, ReportsEmptyFileAsHeaderError )
{
	ASSERT_TRUE( write_input( "" ) );
	const std::array arguments{ "inspect", path.c_str() };
	const auto result = invoke( arguments );

	EXPECT_EQ( result.exit_code, 1 );
	EXPECT_TRUE( result.out.empty() );
	EXPECT_TRUE( result.err.starts_with( path + ":1:1: error: " ) ) << result.err;
}

TEST_F( CommandInput, DefaultsOmittedAddressSizeBeforeKernelBody )
{
	ASSERT_TRUE( write_input(
	    ".version 9.5\n.target sm_80\n.visible .entry ignored() { unsupported body }\n" ) );
	const std::array arguments{ "inspect", path.c_str() };
	const auto result = invoke( arguments );

	EXPECT_EQ( result.exit_code, 0 );
	EXPECT_EQ( result.out, "PTX version: 9.5\nTarget: sm_80\nAddress size: 32\n" );
	EXPECT_TRUE( result.err.empty() );
}

TEST_F( CommandInput, InspectsExplicit32BitAddressSize )
{
	ASSERT_TRUE( write_input( ".version 9.10\n.target sm_80\n.address_size 32\n" ) );
	const std::array arguments{ "inspect", path.c_str() };
	const auto result = invoke( arguments );

	EXPECT_EQ( result.exit_code, 0 );
	EXPECT_EQ( result.out, "PTX version: 9.10\nTarget: sm_80\nAddress size: 32\n" );
	EXPECT_TRUE( result.err.empty() );
}

TEST_F( CommandInput, ReadsSourceWithoutChangingBytes )
{
	using namespace std::string_view_literals;
	const auto source = ".version 9.5\r\n.target sm_80\r\n\0\xFF"sv;
	ASSERT_TRUE( write_input( source ) );

	const auto result = kerneldec::cli::read_source( path );

	ASSERT_TRUE( result ) << result.error();
	EXPECT_EQ( *result, source );
}

TEST( Command, DecompilesCompilerFixturesToGoldenCuda )
{
	for ( const std::string fixture : { "vector_add_u32", "block_reduce_mix", "lineinfo_calls",
	          "struct_params", "struct_calls", "cutlass_mma", "cub_block_scan",
	          "thrust_transform", "triton_masked", "loop_shapes" } )
	{
		SCOPED_TRACE( fixture );
		const auto path = fixture_path( fixture + ".ptx" );
		const auto expected
		    = kerneldec::cli::read_source( fixture_path( fixture + ".decompiled.cu" ) );
		ASSERT_TRUE( expected ) << expected.error();
		const std::array arguments{ "decompile", path.c_str() };
		const auto result = invoke( arguments );

		EXPECT_EQ( result.exit_code, 0 ) << result.err;
		EXPECT_EQ( result.out, *expected );
		EXPECT_EQ( result.out.find( '\r' ), std::string::npos );
		EXPECT_TRUE( result.err.empty() );
	}
}

TEST( Command, FlatDecompilationKeepsOneStatementPerOperationUnderLabels )
{
	const auto path = fixture_path( "block_reduce_mix.ptx" );
	const std::array readable_arguments{ "decompile", path.c_str() };
	const std::array flat_arguments{ "decompile", "--flat", path.c_str() };
	const auto readable = invoke( readable_arguments );
	const auto flat = invoke( flat_arguments );

	ASSERT_EQ( flat.exit_code, 0 ) << flat.err;
	EXPECT_TRUE( flat.err.empty() );
	EXPECT_NE( flat.out.find( "kd_l0:;\n" ), std::string::npos );
	EXPECT_NE( flat.out.find( "    if (kd_r3) goto kd_l0;\n" ), std::string::npos );
	EXPECT_EQ( readable.out.find( "goto" ), std::string::npos );
	EXPECT_NE( readable.out.find( "    while (" ), std::string::npos );

	for ( const auto& arguments : { std::array{ "decompile", path.c_str(), "--flat" },
	          std::array{ "inspect", "--flat", path.c_str() },
	          std::array{ "decompile", "--fiat", path.c_str() } } )
	{
		const auto result = invoke( arguments );
		EXPECT_EQ( result.exit_code, 2 );
		EXPECT_TRUE( result.out.empty() );
		EXPECT_NE( result.err.find( "Usage:" ), std::string::npos );
	}
}

TEST( Command, DecompilesSemanticsProbeDeterministically )
{
	const auto path = fixture_path( "semantics_probe.ptx" );
	const std::array arguments{ "decompile", path.c_str() };
	const auto result = invoke( arguments );

	ASSERT_EQ( result.exit_code, 0 ) << result.err;
	EXPECT_TRUE( result.err.empty() );
	for ( const std::string_view kernel :
	    { "arithmetic_probe(", "comparison_probe(", "builtin_probe(" } )
	{
		EXPECT_NE(
		    result.out.find( "extern \"C\" __global__ void " + std::string( kernel ) ),
		    std::string::npos )
		    << kernel;
	}
	EXPECT_EQ( result.out.find( '\r' ), std::string::npos );
	EXPECT_EQ( invoke( arguments ).out, result.out );
}

TEST_F( CommandInput, ReportsLiftErrorsWithoutPartialCuda )
{
	ASSERT_TRUE( write_input( ".version 9.5\n.target sm_80\n.address_size 64\n"
	                          ".visible .entry supported() { ret; }\n"
	                          ".visible .entry mismatched() {\n.reg .b32 %r;\n"
	                          "add.u64 %r, %r, 1;\n}\n" ) );
	const std::array arguments{ "decompile", path.c_str() };
	const auto result = invoke( arguments );

	EXPECT_EQ( result.exit_code, 1 );
	EXPECT_TRUE( result.out.empty() );
	EXPECT_EQ(
	    result.err, path + ":7:9: error: expected a 64-bit integer or bit-size register\n" );
}

TEST_F( CommandInput, RejectsUnsupportedBodyWithoutPartialCudaButStillInspectsHeader )
{
	ASSERT_TRUE( write_input( ".version 9.5\n.target sm_80\n.address_size 64\n"
	                          ".visible .entry supported() { ret; }\n"
	                          ".visible .entry unsupported() {\nsuld.p.1d.b32.trap %r, [t, "
	                          "{%r}];\nret;\n}\n" ) );
	const std::array decompile_arguments{ "decompile", path.c_str() };
	const auto decompiled = invoke( decompile_arguments );

	EXPECT_EQ( decompiled.exit_code, 1 );
	EXPECT_TRUE( decompiled.out.empty() );
	EXPECT_TRUE( decompiled.err.starts_with( path + ":6:5: error: " ) ) << decompiled.err;

	const std::array inspect_arguments{ "inspect", path.c_str() };
	const auto inspected = invoke( inspect_arguments );

	EXPECT_EQ( inspected.exit_code, 0 );
	EXPECT_EQ( inspected.out, "PTX version: 9.5\nTarget: sm_80\nAddress size: 64\n" );
	EXPECT_TRUE( inspected.err.empty() );
}

TEST_F( CommandInput, RejectsUnsafeEntryNamesWithoutPartialCuda )
{
	for ( const auto* name : { "class", "__kernel", "$kernel" } )
	{
		SCOPED_TRACE( name );
		ASSERT_TRUE(
		    write_input( std::string{ ".version 9.5\n.target sm_80\n.address_size 64\n"
		                              ".visible .entry supported() { ret; }\n"
		                              ".visible .entry " }
		        + name + "() { ret; }\n" ) );
		const std::array arguments{ "decompile", path.c_str() };
		const auto result = invoke( arguments );

		EXPECT_EQ( result.exit_code, 1 );
		EXPECT_TRUE( result.out.empty() );
		EXPECT_TRUE( result.err.starts_with( path + ":5:17: error: " ) ) << result.err;
	}
}

TEST_F( CommandInput, DecompileReportsMalformedHeaderWithoutCuda )
{
	ASSERT_TRUE( write_input( ".version 9.5\n.target sm_80\n.address_size 48\n" ) );
	const std::array arguments{ "decompile", path.c_str() };
	const auto result = invoke( arguments );

	EXPECT_EQ( result.exit_code, 1 );
	EXPECT_TRUE( result.out.empty() );
	EXPECT_TRUE( result.err.starts_with( path + ":3:15: error: " ) ) << result.err;
}

TEST_F( CommandInput, DecompileRejectsDefault32BitAddressingWithoutCuda )
{
	ASSERT_TRUE(
	    write_input( ".version 9.5\n.target sm_80\n.visible .entry kernel() { ret; }\n" ) );
	const std::array arguments{ "decompile", path.c_str() };
	const auto result = invoke( arguments );

	EXPECT_EQ( result.exit_code, 1 );
	EXPECT_TRUE( result.out.empty() );
	EXPECT_TRUE( result.err.starts_with( path + ":" ) ) << result.err;
	EXPECT_NE( result.err.find( ": error: " ), std::string::npos );
}
