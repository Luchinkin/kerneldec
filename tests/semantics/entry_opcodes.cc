#include "entry_opcodes.hh"

#include "probes.hh"
#include "ptx/lexer.hh"

#include <algorithm>
#include <map>
#include <ostream>
#include <set>
#include <string_view>
#include <vector>

namespace kerneldec::semantics
{
	void write_entry_opcodes( std::ostream& output, const probe_module& shard )
	{
		for ( const auto& item : shard.forms )
		{
			for ( const auto& opcode : statement_opcodes( item.instruction ) )
			{
				output << item.name << ' ' << opcode << '\n';
			}
		}
	}

	namespace
	{
		using names = std::set<std::string_view>;
		using manifest = std::map<std::string_view, names>;

		std::string_view next_line( std::string_view& text )
		{
			const auto end = text.find( '\n' );
			auto line = text.substr( 0, end );
			text.remove_prefix( end == text.npos ? text.size() : end + 1 );
			if ( line.ends_with( '\r' ) )
			{
				line.remove_suffix( 1 );
			}
			return line;
		}

		bool is_opcode( std::string_view word )
		{
			if ( word.empty() || word.front() < 'a' || word.front() > 'z' )
			{
				return false;
			}
			const auto token = ptx::lexer( word ).next();
			return token && token->kind == ptx::token_kind::identifier
			    && token->text == word;
		}

		bool read_manifest( std::string_view entries, std::string_view opcodes,
		    manifest& expected, names& module, std::ostream& errors )
		{
			if ( entries.empty() || opcodes.empty() )
			{
				errors << "empty " << ( entries.empty() ? ".entries" : ".opcodes" )
				       << " manifest\n";
				return false;
			}
			while ( !opcodes.empty() )
			{
				const auto line = next_line( opcodes );
				if ( !line.ends_with( ';' )
				    || !is_opcode( line.substr( 0, line.size() - 1 ) ) )
				{
					errors << "malformed .opcodes line: " << line << '\n';
					return false;
				}
				if ( !module.insert( line.substr( 0, line.size() - 1 ) ).second )
				{
					errors << "duplicate .opcodes line: " << line << '\n';
					return false;
				}
			}
			names listed;
			while ( !entries.empty() )
			{
				const auto line = next_line( entries );
				const auto separator = line.find( ' ' );
				const auto name = line.substr( 0, separator );
				constexpr std::string_view name_chars
				    = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ_"
				      "0123456789";
				if ( separator == line.npos || name.empty()
				    || name.find_first_not_of( name_chars ) != name.npos
				    || !is_opcode( line.substr( separator + 1 ) ) )
				{
					errors << "malformed .entries line: " << line << '\n';
					return false;
				}
				const auto opcode = line.substr( separator + 1 );
				if ( !module.contains( opcode ) )
				{
					errors << "unknown .entries opcode: " << line << '\n';
					return false;
				}
				if ( !expected[ name ].insert( opcode ).second )
				{
					errors << "duplicate .entries line: " << line << '\n';
					return false;
				}
				listed.insert( opcode );
			}
			for ( const auto opcode : module )
			{
				if ( !listed.contains( opcode ) )
				{
					errors << "missing .entries opcode: " << opcode << '\n';
					return false;
				}
			}
			return true;
		}

		bool check_body( std::string_view which, std::string_view entry,
		    const manifest& expected, names& seen, std::vector<std::string_view>& body,
		    std::ostream& errors )
		{
			const auto it = expected.find( entry );
			if ( it == expected.end() || !seen.insert( entry ).second )
			{
				errors << which << " PTX: "
				       << ( it == expected.end() ? "unlisted" : "duplicate" )
				       << " kernel " << entry << '\n';
				return false;
			}
			std::sort( body.begin(), body.end() );
			bool valid = true;
			for ( const auto opcode : it->second )
			{
				if ( !std::binary_search( body.begin(), body.end(), opcode ) )
				{
					errors << which << " PTX: " << entry << " missing "
					       << opcode << '\n';
					valid = false;
				}
			}
			return valid;
		}

		// In NVCC inline asm, operand lists can span lines and vector braces aren't scopes.
		bool check_ptx( std::string_view source, std::string_view which,
		    const manifest& expected, names& module, std::ostream& errors )
		{
			using kind = ptx::token_kind;
			ptx::lexer lexer( source );
			lexer.begin_module_body();
			names seen;
			std::vector<std::string_view> body;
			std::string_view entry;
			std::size_t depth = 0;
			std::size_t skip_until = 0;
			bool start = true;
			bool valid = true;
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
				if ( token->kind == kind::end )
				{
					break;
				}
				if ( token->span.offset < skip_until )
				{
					continue;
				}
				const auto word = token->text;
				if ( word == ".source_begin" )
				{
					lexer.skip_intermediate_source( token->span );
					continue;
				}
				if ( word == "{" )
				{
					if ( depth++ == 0 )
					{
						start = true;
						body.clear();
					}
					continue;
				}
				if ( word == "}" )
				{
					if ( depth == 0 )
					{
						errors << which
						       << " PTX: unexpected closing brace\n";
						return false;
					}
					if ( --depth == 0 && !entry.empty() )
					{
						if ( !check_body( which, entry, expected, seen,
						         body, errors ) )
						{
							valid = false;
						}
						entry = {};
					}
					continue;
				}
				if ( depth == 0 )
				{
					if ( word == ".entry" )
					{
						const auto name = lexer.next();
						if ( !name || name->kind != kind::identifier
						    || !entry.empty() )
						{
							errors << which
							       << " PTX: malformed .entry\n";
							return false;
						}
						entry = name->text;
					}
					else if ( word == ";" || word == ".func" )
					{
						entry = {};
					}
					continue;
				}
				if ( entry.empty() )
				{
					continue;
				}
				if ( word == ";" )
				{
					start = true;
				}
				else if ( start && word == ".loc" )
				{
					skip_until
					    = source.find_first_of( "\r\n", token->span.offset );
				}
				else if ( start && word == "@" )
				{
					auto guard = lexer.next();
					if ( guard && guard->kind == kind::bang )
					{
						guard = lexer.next();
					}
					if ( !guard || guard->kind != kind::identifier )
					{
						errors << which << " PTX: invalid guard in "
						       << entry << '\n';
						return false;
					}
				}
				else if ( start )
				{
					const auto next = lexer.peek();
					if ( next && next->kind == kind::colon )
					{
						(void)lexer.next();
						continue;
					}
					start = false;
					if ( token->kind == kind::identifier
					    && !word.starts_with( '.' ) )
					{
						body.push_back( word );
						module.insert( word );
					}
				}
			}
			if ( depth != 0 || !entry.empty() )
			{
				errors << which << " PTX: incomplete body " << entry << '\n';
				return false;
			}
			for ( const auto& [ name, opcodes ] : expected )
			{
				if ( !seen.contains( name ) )
				{
					errors << which << " PTX: missing kernel " << name << '\n';
					valid = false;
				}
			}
			return valid;
		}
	}

	bool check_entry_opcodes( std::string_view entries, std::string_view opcodes,
	    std::string_view original, std::string_view recompiled, std::ostream& errors,
	    std::ostream& report )
	{
		manifest expected;
		names module;
		if ( !read_manifest( entries, opcodes, expected, module, errors ) )
		{
			return false;
		}
		names before, after;
		const bool original_ok
		    = check_ptx( original, "original", expected, before, errors );
		const bool recompiled_ok
		    = check_ptx( recompiled, "recompiled", expected, after, errors );
		const auto family
		    = []( std::string_view word ) { return word.substr( 0, word.find( '.' ) ); };
		names families;
		for ( const auto opcode : module )
		{
			families.insert( family( opcode ) );
		}
		const auto differences
		    = [ & ]( const names& left, const names& right, std::string_view which )
		{
			for ( const auto opcode : left )
			{
				if ( !right.contains( opcode )
				    && families.contains( family( opcode ) ) )
				{
					report << "note: only in the " << which
					       << " PTX: " << opcode << '\n';
				}
			}
		};
		differences( before, after, "original" );
		differences( after, before, "recompiled" );
		report << ( original_ok && recompiled_ok ? "identical" : "mismatched" )
		       << " spellings of " << module.size() << " expected opcodes across "
		       << expected.size() << " kernels\n";
		return original_ok && recompiled_ok;
	}
}
