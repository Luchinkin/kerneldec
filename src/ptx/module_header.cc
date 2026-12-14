#include "header_parser.hh"
#include "lexer.hh"

#include <charconv>
#include <system_error>
#include <utility>

namespace kerneldec::ptx
{
	namespace
	{
		bool is_target( std::string_view value )
		{
			if ( value.starts_with( "sm_" ) )
			{
				value.remove_prefix( 3 );
			}
			else if ( value.starts_with( "compute_" ) )
			{
				value.remove_prefix( 8 );
			}
			else
			{
				return false;
			}
			if ( !value.empty() && ( value.back() == 'a' || value.back() == 'f' ) )
			{
				value.remove_suffix( 1 );
			}
			if ( value.empty() )
			{
				return false;
			}
			const auto& characters
			    = std::use_facet<std::ctype<char>>( std::locale::classic() );
			for ( const char ch : value )
			{
				if ( !characters.is( std::ctype_base::digit, ch ) )
				{
					return false;
				}
			}
			return true;
		}

		class header_reader
		{
		public:
			explicit header_reader( lexer& input )
			    : input_( input )
			{
			}

			std::expected<module_header, diagnostic> parse()
			{
				return read_version()
				    .and_then( [ this ] { return read_target(); } )
				    .and_then( [ this ] { return read_address_size(); } )
				    .transform( [ this ] { return std::move( result_ ); } );
			}

		private:
			std::expected<token, diagnostic> expect( token_kind kind,
			    std::string_view message, std::string_view spelling = {} )
			{
				return input_.next().and_then(
				    [ = ]( token value ) -> std::expected<token, diagnostic>
				    {
					    if ( value.kind != kind
					        || ( !spelling.empty() && value.text != spelling ) )
					    {
						    return std::unexpected( diagnostic{
						        value.span, std::string( message ) } );
					    }
					    return value;
				    } );
			}

			std::expected<unsigned, diagnostic> read_unsigned( source_span& span )
			{
				return expect(
				    token_kind::integer, "expected unsigned decimal integer" )
				    .and_then(
				        [ &span ](
				            token value ) -> std::expected<unsigned, diagnostic>
				        {
					        unsigned result{};
					        const auto parsed = std::from_chars(
					            value.text.data(),
					            value.text.data() + value.text.size(), result );
					        if ( parsed.ec == std::errc::result_out_of_range )
					        {
						        return std::unexpected(
						            diagnostic{ value.span,
						                "unsigned decimal integer is out "
						                "of range" } );
					        }
					        if ( parsed.ec != std::errc{}
					            || parsed.ptr
					                != value.text.data() + value.text.size() )
					        {
						        return std::unexpected( diagnostic{
						            value.span,
						            "expected unsigned decimal integer" } );
					        }
					        span = value.span;
					        return result;
				        } );
			}

			void finish_at( source_span span )
			{
				result_.span.length
				    = span.offset + span.length - result_.span.offset;
			}

			std::expected<void, diagnostic> read_version()
			{
				auto directive = expect(
				    token_kind::identifier, "expected '.version'", ".version" );
				if ( !directive )
				{
					return std::unexpected( std::move( directive.error() ) );
				}
				result_.span.offset = directive->span.offset;
				auto major = read_unsigned( result_.version_span );
				if ( !major )
				{
					return std::unexpected( std::move( major.error() ) );
				}
				auto dot = expect(
				    token_kind::dot, "expected '.' between version components" );
				if ( !dot )
				{
					return std::unexpected( std::move( dot.error() ) );
				}
				source_span minor_span;
				auto minor = read_unsigned( minor_span );
				if ( !minor )
				{
					return std::unexpected( std::move( minor.error() ) );
				}
				result_.version_major = *major;
				result_.version_minor = *minor;
				result_.version_span.length = minor_span.offset + minor_span.length
				    - result_.version_span.offset;
				return {};
			}

			// Only the first .target must start with an architecture. The last architecture wins.
			std::expected<void, diagnostic> read_target()
			{
				auto directive = expect(
				    token_kind::identifier, "expected '.target'", ".target" );
				if ( !directive )
				{
					return std::unexpected( std::move( directive.error() ) );
				}
				auto target = expect( token_kind::identifier,
				    "expected target 'sm_<digits>[a|f]' or "
				    "'compute_<digits>[a|f]'" );
				if ( !target )
				{
					return std::unexpected( std::move( target.error() ) );
				}
				if ( !is_target( target->text ) )
				{
					return std::unexpected( diagnostic{ target->span,
					    "expected target 'sm_<digits>[a|f]' or "
					    "'compute_<digits>[a|f]'" } );
				}
				add_entry( *target );
				for ( ;; )
				{
					auto next = input_.peek();
					if ( !next )
					{
						return std::unexpected( std::move( next.error() ) );
					}
					if ( next->kind == token_kind::identifier
					    && next->text == ".target" )
					{
						(void)input_.next();
					}
					else if ( next->kind == token_kind::comma )
					{
						(void)input_.next();
					}
					else
					{
						return {};
					}
					auto option = expect( token_kind::identifier,
					    "expected target option identifier" );
					if ( !option )
					{
						return std::unexpected(
						    std::move( option.error() ) );
					}
					if ( option->text.find( '.' ) != std::string_view::npos )
					{
						return std::unexpected( diagnostic{ option->span,
						    "expected target option identifier" } );
					}
					add_entry( *option );
				}
			}

			void add_entry( const token& value )
			{
				if ( is_target( value.text ) )
				{
					result_.target = value.text;
					result_.target_span = value.span;
					result_.architectures.push_back(
					    { std::string( value.text ), value.span } );
				}
				else
				{
					result_.target_options.push_back(
					    { std::string( value.text ), value.span } );
				}
				finish_at( value.span );
			}

			std::expected<void, diagnostic> read_address_size()
			{
				auto next = input_.peek();
				if ( !next )
				{
					return std::unexpected( std::move( next.error() ) );
				}
				if ( next->kind != token_kind::identifier
				    || next->text != ".address_size" )
				{
					return {};
				}
				(void)input_.next();
				source_span width_span;
				auto width = read_unsigned( width_span );
				if ( !width )
				{
					return std::unexpected( std::move( width.error() ) );
				}
				const auto end = width_span.offset + width_span.length;
				const auto source = input_.source();
				if ( end + 1 < source.size() && source[ end ] == '.'
				    && std::use_facet<std::ctype<char>>( std::locale::classic() )
				        .is( std::ctype_base::digit, source[ end + 1 ] ) )
				{
					return std::unexpected( diagnostic{ { end, 1 },
					    "address size cannot be a decimal fraction" } );
				}
				if ( *width != 32 && *width != 64 )
				{
					return std::unexpected( diagnostic{
					    width_span, "address size must be 32 or 64" } );
				}
				result_.address_size = *width;
				result_.address_size_span = width_span;
				finish_at( width_span );
				return {};
			}

			lexer& input_;
			module_header result_;
		};
	}

	std::expected<module_header, diagnostic> parse_module_header( lexer& input )
	{
		return header_reader( input ).parse();
	}

	std::expected<module_header, diagnostic> parse_module_header( std::string_view text )
	{
		lexer input( text );
		return parse_module_header( input );
	}
}
