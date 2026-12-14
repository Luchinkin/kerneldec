#include "lexer.hh"

#include <utility>

namespace kerneldec::ptx
{
	lexer::lexer( std::string_view source )
	    : source_( source )
	    , characters_( std::use_facet<std::ctype<char>>( std::locale::classic() ) )
	{
	}

	std::expected<token, diagnostic> lexer::next()
	{
		if ( failure_ )
		{
			return std::unexpected( *failure_ );
		}
		if ( lookahead_ )
		{
			const auto result = *lookahead_;
			lookahead_.reset();
			return result;
		}
		auto result = scan();
		if ( !result )
		{
			failure_ = result.error();
		}
		return result;
	}

	std::expected<token, diagnostic> lexer::peek()
	{
		if ( !lookahead_ )
		{
			auto result = next();
			if ( !result )
			{
				return std::unexpected( std::move( result.error() ) );
			}
			lookahead_ = *result;
		}
		return *lookahead_;
	}

	std::size_t lexer::offset() const noexcept
	{
		if ( failure_ )
		{
			return failure_->span.offset;
		}
		return lookahead_ ? lookahead_->span.offset : offset_;
	}

	std::string_view lexer::source() const noexcept
	{
		return source_;
	}

	void lexer::begin_module_body() noexcept
	{
		module_body_ = true;
		if ( lookahead_ )
		{
			offset_ = lookahead_->span.offset;
			lookahead_.reset();
		}
	}

	void lexer::skip_intermediate_source( source_span opening )
	{
		// This is a heredoc, not PTX: quotes, braces and comments have no syntax.
		constexpr std::string_view blanks = " \t\v\f";
		constexpr std::string_view newline = "\r\n";
		auto end = source_.find_first_of( newline, offset_ );
		if ( source_.substr( offset_, end - offset_ ).find_first_not_of( blanks )
		    != std::string_view::npos )
		{
			failure_ = diagnostic{ opening, "expected a newline after .source_begin" };
			return;
		}
		bool file_field{};
		while ( end != std::string_view::npos )
		{
			const auto begin = end + 1;
			end = source_.find_first_of( newline, begin );
			auto line = source_.substr( begin, end - begin );
			const auto last = line.find_last_not_of( blanks );
			if ( last == std::string_view::npos )
			{
				continue;
			}
			line = line.substr( 0, last + 1 );
			line.remove_prefix( line.find_first_not_of( blanks ) );
			if ( line == ".source_end" )
			{
				offset_ = begin + last + 1;
				return;
			}
			// A later block's header must not hide intervening PTX if this
			// block lacks its terminator. A bare mention in raw text is fine.
			file_field = file_field || line.contains( ".sourceFileName" );
			if ( file_field && line.ends_with( ".source_begin" ) )
			{
				break;
			}
		}
		failure_ = diagnostic{ opening, "unterminated .source_begin" };
	}

	bool lexer::follows( std::size_t position ) const
	{
		if ( position >= source_.size() )
		{
			return false;
		}
		const char ch = source_[ position ];
		return characters_.is( std::ctype_base::alnum, ch ) || ch == '_' || ch == '$';
	}

	std::expected<token, diagnostic> lexer::scan_number()
	{
		const auto start = offset_;
		const auto at = [ this ]( std::size_t position )
		{ return position < source_.size() ? source_[ position ] : '\0'; };
		const auto skip = [ this ]( std::ctype_base::mask category )
		{
			const auto begin = offset_;
			while ( offset_ < source_.size()
			    && characters_.is( category, source_[ offset_ ] ) )
			{
				++offset_;
			}
			return offset_ - begin;
		};
		const auto finish = [ this, start ]( token_kind kind,
		                        bool malformed ) -> std::expected<token, diagnostic>
		{
			while ( follows( offset_ ) )
			{
				malformed = true;
				++offset_;
			}
			const source_span span{ start, offset_ - start };
			if ( malformed )
			{
				return std::unexpected( diagnostic{ span,
				    kind == token_kind::integer
				        ? "malformed integer literal"
				        : "malformed floating-point literal" } );
			}
			return token{ kind, source_.substr( start, span.length ), span };
		};
		const char marker = at( start + 1 );
		if ( at( start ) == '0' )
		{
			const bool binary = module_body_ && ( marker == 'b' || marker == 'B' );
			if ( marker == 'x' || marker == 'X' || binary )
			{
				offset_ += 2;
				const auto digits = skip( std::ctype_base::xdigit );
				const bool malformed = digits == 0
				    || ( binary
				        && source_.substr( start + 2, digits )
				                .find_first_not_of( "01" )
				            != std::string_view::npos );
				if ( at( offset_ ) == 'U' )
				{
					++offset_;
				}
				return finish( token_kind::integer, malformed );
			}
			const bool single = marker == 'f' || marker == 'F';
			if ( module_body_ && ( single || marker == 'd' || marker == 'D' ) )
			{
				offset_ += 2;
				const auto digits = skip( std::ctype_base::xdigit );
				return finish(
				    token_kind::floating, digits != ( single ? 8u : 16u ) );
			}
		}
		skip( std::ctype_base::digit );
		bool floating = false;
		bool malformed = false;
		if ( module_body_ && at( offset_ ) == '.' )
		{
			floating = true;
			++offset_;
			skip( std::ctype_base::digit );
		}
		if ( module_body_ && ( at( offset_ ) == 'e' || at( offset_ ) == 'E' ) )
		{
			floating = true;
			++offset_;
			if ( at( offset_ ) == '+' || at( offset_ ) == '-' )
			{
				++offset_;
			}
			malformed = skip( std::ctype_base::digit ) == 0;
		}
		if ( floating )
		{
			return finish( token_kind::floating, malformed );
		}
		const bool invalid_octal = module_body_ && at( start ) == '0'
		    && source_.substr( start, offset_ - start ).find_first_of( "89" )
		        != std::string_view::npos;
		if ( at( offset_ ) == 'U' )
		{
			++offset_;
		}
		return finish( token_kind::integer, invalid_octal );
	}

	std::expected<token, diagnostic> lexer::scan_string()
	{
		const auto start = offset_++;
		while ( offset_ < source_.size() && source_[ offset_ ] != '"'
		    && source_[ offset_ ] != '\n' && source_[ offset_ ] != '\r' )
		{
			offset_ += source_[ offset_ ] == '\\' && offset_ + 1 < source_.size()
			        && source_[ offset_ + 1 ] != '\n' && source_[ offset_ + 1 ] != '\r'
			    ? 2
			    : 1;
		}
		if ( offset_ == source_.size() || source_[ offset_ ] != '"' )
		{
			return std::unexpected( diagnostic{
			    { start, offset_ - start }, "unterminated string literal" } );
		}
		++offset_;
		return token{ token_kind::string, source_.substr( start, offset_ - start ),
		    { start, offset_ - start } };
	}

	std::expected<token, diagnostic> lexer::scan()
	{
		while ( offset_ < source_.size() )
		{
			const char ch = source_[ offset_ ];
			if ( characters_.is( std::ctype_base::space, ch ) )
			{
				++offset_;
				continue;
			}
			if ( ch != '/' || offset_ + 1 == source_.size() )
			{
				break;
			}
			if ( source_[ offset_ + 1 ] == '/' )
			{
				offset_ += 2;
				while ( offset_ < source_.size() && source_[ offset_ ] != '\n'
				    && source_[ offset_ ] != '\r' )
				{
					++offset_;
				}
			}
			else if ( source_[ offset_ + 1 ] == '*' )
			{
				const auto end = source_.find( "*/", offset_ + 2 );
				if ( end == std::string_view::npos )
				{
					return std::unexpected(
					    diagnostic{ { offset_, source_.size() - offset_ },
					        "unterminated block comment" } );
				}
				offset_ = end + 2;
			}
			else
			{
				break;
			}
		}

		const auto start = offset_;
		if ( start == source_.size() )
		{
			return token{ token_kind::end, source_.substr( start ), { start, 0 } };
		}
		const char first = source_[ offset_ ];
		const bool leading_fraction = module_body_ && first == '.'
		    && characters_.is( std::ctype_base::digit,
		        offset_ + 1 < source_.size() ? source_[ offset_ + 1 ] : '\0' );
		if ( characters_.is( std::ctype_base::digit, first ) || leading_fraction )
		{
			return scan_number();
		}

		// Like ptxas, keep %3 and %reg as identifiers; only a bare % is remainder.
		if ( module_body_ && first == '%' && !follows( start + 1 ) )
		{
			++offset_;
			return token{
			    token_kind::percent, source_.substr( start, 1 ), { start, 1 } };
		}
		const bool dotted_identifier = first == '.' && offset_ + 1 < source_.size()
		    && ( characters_.is( std::ctype_base::alpha, source_[ offset_ + 1 ] )
		        || source_[ offset_ + 1 ] == '_' || source_[ offset_ + 1 ] == '$' );
		if ( characters_.is( std::ctype_base::alpha, first ) || first == '_' || first == '$'
		    || first == '%' || dotted_identifier )
		{
			++offset_;
			while ( offset_ < source_.size() )
			{
				const char ch = source_[ offset_ ];
				if ( characters_.is( std::ctype_base::alnum, ch ) || ch == '_'
				    || ch == '$' )
				{
					++offset_;
				}
				else if ( ch == '.' && offset_ + 1 < source_.size()
				    && ( characters_.is(
				             std::ctype_base::alnum, source_[ offset_ + 1 ] )
				        || source_[ offset_ + 1 ] == '_'
				        || source_[ offset_ + 1 ] == '$' ) )
				{
					++offset_;
				}
				else if ( ch == ':' && offset_ + 2 < source_.size()
				    && source_[ offset_ + 1 ] == ':'
				    && source_.substr( start, offset_ - start ).contains( '.' )
				    && ( characters_.is(
				             std::ctype_base::alnum, source_[ offset_ + 2 ] )
				        || source_[ offset_ + 2 ] == '_' ) )
				{
					offset_ += 2;
				}
				// The `.sp::2:4` sparsity factors of spcompress/spdecompress.
				else if ( ch == ':' && offset_ + 1 < source_.size()
				    && source_.substr( start, offset_ - start ).contains( "::" )
				    && characters_.is(
				        std::ctype_base::digit, source_[ offset_ - 1 ] )
				    && characters_.is(
				        std::ctype_base::digit, source_[ offset_ + 1 ] ) )
				{
					++offset_;
				}
				else
				{
					break;
				}
			}
			if ( offset_ == start + 1 && module_body_ && first == '_' )
			{
				return token{
				    token_kind::sink, source_.substr( start, 1 ), { start, 1 } };
			}
			if ( offset_ == start + 1
			    && ( first == '_' || first == '$' || first == '%' ) )
			{
				return std::unexpected( diagnostic{
				    { start, 1 }, "expected identifier after prefix" } );
			}
			return token{ token_kind::identifier,
			    source_.substr( start, offset_ - start ), { start, offset_ - start } };
		}

		if ( first == '"' && module_body_ )
		{
			return scan_string();
		}

		token_kind kind{};
		const auto second
		    = module_body_ && start + 1 < source_.size() ? source_[ start + 1 ] : '\0';
		const auto pair = [ this, start ]( token_kind op )
		{
			offset_ += 2;
			return token{ op, source_.substr( start, 2 ), { start, 2 } };
		};
		switch ( first )
		{
		case '.':
			kind = token_kind::dot;
			break;
		case ',':
			kind = token_kind::comma;
			break;
		case ';':
			kind = token_kind::semicolon;
			break;
		case ':':
			kind = token_kind::colon;
			break;
		case '(':
			kind = token_kind::left_paren;
			break;
		case ')':
			kind = token_kind::right_paren;
			break;
		case '{':
			kind = token_kind::left_brace;
			break;
		case '}':
			kind = token_kind::right_brace;
			break;
		case '[':
			kind = token_kind::left_bracket;
			break;
		case ']':
			kind = token_kind::right_bracket;
			break;
		case '<':
			if ( second == '<' || second == '=' )
			{
				return pair( second == '<' ? token_kind::shift_left
				                           : token_kind::less_equal );
			}
			kind = token_kind::less;
			break;
		case '>':
			if ( second == '>' || second == '=' )
			{
				return pair( second == '>' ? token_kind::shift_right
				                           : token_kind::greater_equal );
			}
			kind = token_kind::greater;
			break;
		case '@':
			kind = token_kind::at;
			break;
		case '!':
			if ( second == '=' )
			{
				return pair( token_kind::not_equal );
			}
			kind = token_kind::bang;
			break;
		case '|':
			if ( second == '|' )
			{
				return pair( token_kind::logical_or );
			}
			kind = token_kind::pipe;
			break;
		case '+':
			kind = token_kind::plus;
			break;
		case '-':
			kind = token_kind::minus;
			break;
		case '=':
			if ( second == '=' )
			{
				return pair( token_kind::equal_equal );
			}
			kind = token_kind::equals;
			break;
		default:
			if ( !module_body_ )
			{
				return std::unexpected(
				    diagnostic{ { start, 1 }, "unsupported character" } );
			}
			switch ( first )
			{
			case '*':
				kind = token_kind::star;
				break;
			case '/':
				kind = token_kind::slash;
				break;
			case '&':
				if ( second == '&' )
				{
					return pair( token_kind::logical_and );
				}
				kind = token_kind::ampersand;
				break;
			case '^':
				kind = token_kind::caret;
				break;
			case '~':
				kind = token_kind::tilde;
				break;
			case '?':
				kind = token_kind::question;
				break;
			default:
				return std::unexpected(
				    diagnostic{ { start, 1 }, "unsupported character" } );
			}
		}
		++offset_;
		return token{ kind, source_.substr( start, 1 ), { start, 1 } };
	}
}
