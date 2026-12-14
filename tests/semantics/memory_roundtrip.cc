#include "memory_roundtrip.hh"

#include "ptx/lexer.hh"

#include <algorithm>
#include <map>
#include <ostream>
#include <vector>

namespace kerneldec::semantics
{
	namespace
	{
		std::string_view take( std::string_view& text, char separator )
		{
			const auto end = text.find( separator );
			const auto field = text.substr( 0, end );
			text.remove_prefix( end == text.npos ? text.size() : end + 1 );
			return field;
		}

		bool memory( std::string_view word )
		{
			return word.starts_with( "ld." ) || word.starts_with( "st." )
			    || word.starts_with( "ldu." );
		}

		bool ordering( std::string_view part )
		{
			return part == "acquire" || part == "release" || part == "relaxed";
		}

		bool scope( std::string_view part )
		{
			return part == "cta" || part == "cluster" || part == "gpu" || part == "sys";
		}

		// The GPU checks values, but cannot see these modifiers. NVCC can legitimately
		// narrow, combine or eliminate plain (including default .weak) transfers.
		bool needs_check( std::string_view opcode )
		{
			while ( !opcode.empty() )
			{
				const auto part = take( opcode, '.' );
				if ( part.starts_with( "L1::" ) || part.starts_with( "L2::" )
				    || part == "nc" || part == "volatile" || part == "mmio"
				    || part == "ca" || part == "cg" || part == "cs" || part == "lu"
				    || part == "cv" || part == "wb" || part == "wt"
				    || ( ordering( part )
				        && scope( opcode.substr( 0, opcode.find( '.' ) ) ) ) )
				{
					return true;
				}
			}
			return false;
		}

		using opcodes = std::vector<std::string_view>;
		struct kernel
		{
			opcodes expected;
			opcodes original;
			opcodes recompiled;
		};
		using kernels = std::map<std::string_view, kernel>;

		// Lex the whole body, including nested inline asm and braced vector operands.
		// A line may contain several instructions, and comments are not evidence.
		bool collect( std::string_view source, std::string_view which, kernels& table,
		    opcodes kernel::* destination, std::ostream& errors )
		{
			ptx::lexer lexer( source );
			lexer.begin_module_body();
			opcodes* body = nullptr;
			std::size_t depth = 0;
			for ( ;; )
			{
				const auto token = lexer.next();
				if ( !token )
				{
					errors << which << " PTX at byte "
					       << token.error().span.offset << ": "
					       << token.error().message << '\n';
					return false;
				}
				if ( token->kind == ptx::token_kind::end )
				{
					break;
				}
				const auto word = token->text;
				if ( word == ".source_begin" )
				{
					lexer.skip_intermediate_source( token->span );
				}
				else if ( word == "{" )
				{
					++depth;
				}
				else if ( word == "}" )
				{
					if ( depth == 0 )
					{
						errors << which
						       << " PTX: unexpected closing brace\n";
						return false;
					}
					if ( --depth == 0 )
					{
						body = nullptr;
					}
				}
				else if ( depth == 0 && word == ".entry" )
				{
					const auto name = lexer.next();
					if ( !name || name->kind != ptx::token_kind::identifier )
					{
						errors << which << " PTX: malformed .entry\n";
						return false;
					}
					const auto it = table.find( name->text );
					body = it == table.end() ? nullptr
					                         : &( it->second.*destination );
				}
				else if ( depth != 0 && body && memory( word ) )
				{
					body->push_back( word );
				}
			}
			if ( depth != 0 )
			{
				errors << which << " PTX: incomplete body\n";
				return false;
			}
			return true;
		}
	}

	std::string normalized_memory_opcode( std::string_view opcode )
	{
		if ( !memory( opcode ) )
		{
			return std::string( opcode );
		}
		const auto base = take( opcode, '.' );
		// Uniform loads use the same const pointer dereference as ordinary loads.
		std::string result( base == "ldu" ? "ld" : base );
		// An ordinary pointer access has the default .weak semantics.
		if ( opcode.starts_with( "weak." ) )
		{
			opcode.remove_prefix( 5 );
		}
		// __nv_atomic_{load,store}_n takes a generic pointer. Only the scalar
		// order.scope.space.type form loses its space, never its order or scope.
		auto fields = opcode;
		const auto order = take( fields, '.' );
		const auto domain = take( fields, '.' );
		const auto space = take( fields, '.' );
		if ( ordering( order ) && scope( domain ) && !fields.empty()
		    && !fields.contains( '.' )
		    && ( space == "global" || space == "shared" || space == "shared::cta" ) )
		{
			result.append( "." ).append( order ).append( "." ).append( domain );
			opcode = fields;
		}
		while ( !opcode.empty() )
		{
			auto part = take( opcode, '.' );
			// __cvta_shared_to_generic addresses CTA shared memory by default.
			if ( part == "shared::cta" )
			{
				part = "shared";
			}
			// Inline asm spells the equivalent ld.global.{ca,cg,cs}.nc order.
			if ( part == "nc"
			    && ( opcode.starts_with( "ca." ) || opcode.starts_with( "cg." )
			        || opcode.starts_with( "cs." ) ) )
			{
				result.append( "." ).append( take( opcode, '.' ) );
			}
			// CUDA transfers the bits via equal-width integer/vector types; NVCC
			// may select a different element class. Never change the lane count.
			if ( opcode.empty() && !part.empty()
			    && std::string_view( "busf" ).contains( part.front() ) )
			{
				const auto width = part.substr( 1 );
				if ( width == "8" || width == "16" || width == "32"
				    || width == "64" )
				{
					result.append( ".b" ).append( width );
					break;
				}
			}
			result.append( "." ).append( part );
		}
		return result;
	}

	bool check_memory_roundtrip( std::string_view entries, std::string_view original,
	    std::string_view recompiled, std::ostream& errors, std::ostream& report )
	{
		if ( entries.empty() )
		{
			errors << "empty .entries manifest\n";
			return false;
		}
		kernels table;
		std::size_t plain = 0;
		while ( !entries.empty() )
		{
			auto line = take( entries, '\n' );
			if ( line.ends_with( '\r' ) )
			{
				line.remove_suffix( 1 );
			}
			auto opcode = line;
			const auto name = take( opcode, ' ' );
			if ( name.empty() || opcode.empty()
			    || opcode.find_first_of( " \t" ) != opcode.npos )
			{
				errors << "malformed .entries line: " << line << '\n';
				return false;
			}
			// The ABI can eliminate parameter staging or change its transfer widths.
			if ( !memory( opcode ) || opcode.contains( ".param" ) )
			{
				continue;
			}
			if ( !needs_check( opcode ) )
			{
				++plain;
				continue;
			}
			table[ name ].expected.push_back( opcode );
		}
		if ( !table.empty()
		    && ( !collect( original, "original", table, &kernel::original, errors )
		        || !collect(
		            recompiled, "recompiled", table, &kernel::recompiled, errors ) ) )
		{
			return false;
		}
		std::size_t checked = 0;
		std::size_t exact = 0;
		std::size_t normalized = 0;
		for ( const auto& [ name, body ] : table )
		{
			for ( const auto opcode : body.expected )
			{
				++checked;
				if ( std::ranges::find( body.original, opcode )
				    == body.original.end() )
				{
					errors << "original PTX: " << name << " missing " << opcode
					       << '\n';
					continue;
				}
				if ( std::ranges::find( body.recompiled, opcode )
				    != body.recompiled.end() )
				{
					++exact;
					continue;
				}
				const auto key = normalized_memory_opcode( opcode );
				if ( std::ranges::any_of( body.recompiled,
				         [ & ]( std::string_view candidate )
				         {
					         return normalized_memory_opcode( candidate )
					             == key;
				         } ) )
				{
					++normalized;
				}
				else
				{
					errors << "recompiled PTX: " << name << " missing "
					       << opcode << '\n';
				}
			}
		}
		report << "memory opcodes: checked " << checked << ", exact " << exact
		       << ", normalized " << normalized << ", skipped plain " << plain << '\n';
		return checked == exact + normalized;
	}
}
