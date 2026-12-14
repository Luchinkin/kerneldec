#include "records.hh"

#include "indices.hh"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

namespace kerneldec::cuda::structure
{
	namespace
	{
		constexpr std::size_t unknown = std::numeric_limits<std::size_t>::max();
		// Wrapped offsets could otherwise generate gigabytes of padding.
		constexpr std::uint64_t max_record_end = std::uint64_t{ 1 } << 16;
		constexpr std::size_t max_terms = 8;
		constexpr std::size_t max_term_steps = 32;

		std::optional<std::uint32_t> field_bytes( ir::width type )
		{
			switch ( type )
			{
			case ir::width::b8:
				return std::uint32_t{ 1 };
			case ir::width::b16:
				return std::uint32_t{ 2 };
			case ir::width::b32:
				return std::uint32_t{ 4 };
			case ir::width::b64:
				return std::uint32_t{ 8 };
			case ir::width::b1:
			case ir::width::b128:
				break;
			}
			return std::nullopt;
		}

		std::uint32_t bytes_of( ir::width type )
		{
			return ( ir::bit_count( type ) + 7 ) / 8;
		}

		bool observable( ir::address_space space, ir::memory_access access,
		    const ir::cache_hints& hints, ir::width type )
		{
			return ( space == ir::address_space::global
			           || space == ir::address_space::generic )
			    && access == ir::memory_access::weak && !hints.any()
			    && field_bytes( type ).has_value();
		}

		struct base_key
		{
			enum class kind : std::uint8_t
			{
				variable,
				parameter,
				symbol,
			};

			using id = std::tuple<std::uint8_t, std::uint32_t, int>;

			kind which{};
			std::uint32_t index{};
			// The window a `cvta` conversion produced the base value in, if any.
			std::optional<ir::address_space> window{};

			[[nodiscard]] id identity() const
			{
				return { std::to_underlying( which ), index,
				    window ? std::to_underlying( *window ) + 1 : 0 };
			}

			bool operator==( const base_key& ) const = default;
		};

		// An ambiguous address still rules out records for the bases it aliases.
		struct decomposition
		{
			std::optional<base_key> key;
			ir::expression_id base;
			std::uint32_t offset{};
			std::vector<base_key> poisoned;
		};

		class analyzer
		{
		public:
			analyzer( const ir::kernel& kernel, const fold_plan& plan )
			    : kernel_( kernel )
			    , plan_( plan )
			    , expressions_{ kernel, plan.at_read, plan.at_variable }
			{
				definitions_.assign( kernel.variables.size(), std::nullopt );
				defined_.assign( kernel.variables.size(), false );
			}

			// Last evaluation site per expression after active substitutions.
			[[nodiscard]] std::vector<std::size_t> positions() const
			{
				std::vector<std::size_t> result(
				    kernel_.expressions.size(), unknown );
				std::vector<std::uint32_t> stamps( kernel_.expressions.size(), 0 );
				std::uint32_t generation = 0;
				std::vector<ir::expression_id> pending;
				std::vector<ir::expression_id> operands;
				const auto walk
				    = [ & ]( ir::expression_id root, std::size_t statement )
				{
					++generation;
					pending.clear();
					pending.push_back( root );
					while ( !pending.empty() )
					{
						const auto id = pending.back();
						pending.pop_back();
						if ( id.index >= kernel_.expressions.size()
						    || stamps[ id.index ] == generation )
						{
							continue;
						}
						stamps[ id.index ] = generation;
						if ( result[ id.index ] == unknown
						    || result[ id.index ] < statement )
						{
							result[ id.index ] = statement;
						}
						const auto& value = kernel_.expressions[ id.index ];
						if ( const auto next = substituted( id ) )
						{
							pending.push_back( *next );
						}
						operands.clear();
						if ( children( value, operands ) )
						{
							pending.insert( pending.end(),
							    operands.begin(), operands.end() );
						}
					}
				};
				for ( std::size_t statement = 0;
				    statement < kernel_.statements.size(); ++statement )
				{
					for ( const auto root : plan_.effects[ statement ].roots )
					{
						walk( root, statement );
					}
				}
				for ( const auto& site : plan_.at_statement )
				{
					walk( site.value, site.statement );
				}
				return result;
			}

			[[nodiscard]] std::optional<std::size_t> definition(
			    std::uint32_t variable )
			{
				if ( variable >= definitions_.size() )
				{
					return std::nullopt;
				}
				if ( defined_[ variable ] )
				{
					return definitions_[ variable ];
				}
				defined_[ variable ] = true;
				std::optional<std::size_t> found;
				for ( std::size_t statement = 0; statement < plan_.effects.size();
				    ++statement )
				{
					const auto& writes = plan_.effects[ statement ].writes;
					if ( std::ranges::find( writes, variable ) == writes.end() )
					{
						continue;
					}
					if ( found )
					{
						return std::nullopt;
					}
					found = statement;
				}
				if ( !found || plan_.removed[ *found ] )
				{
					return std::nullopt;
				}
				const auto& statement = kernel_.statements[ *found ];
				const auto* assign
				    = std::get_if<ir::assign>( &statement.operation );
				if ( !assign || statement.guard
				    || assign->destination.index != variable )
				{
					return std::nullopt;
				}
				definitions_[ variable ] = found;
				return found;
			}

			// A record base must have the same value at every access.
			[[nodiscard]] bool stable( ir::expression_id node, base_key& key )
			{
				node = indices::resolved( kernel_, plan_, node );
				if ( node.index >= kernel_.expressions.size() )
				{
					return false;
				}
				const auto& value = kernel_.expressions[ node.index ];
				if ( value.type != ir::width::b64 )
				{
					return false;
				}
				if ( const auto* read
				    = std::get_if<ir::parameter_read>( &value.operation ) )
				{
					if ( read->parameter.index >= kernel_.parameters.size() )
					{
						return false;
					}
					key = { base_key::kind::parameter, read->parameter.index,
					    std::nullopt };
					return true;
				}
				if ( const auto* read
				    = std::get_if<ir::variable_read>( &value.operation ) )
				{
					if ( !definition( read->variable.index ) )
					{
						return false;
					}
					key = { base_key::kind::variable, read->variable.index,
					    std::nullopt };
					return true;
				}
				if ( const auto* address
				    = std::get_if<ir::symbol_address>( &value.operation ) )
				{
					key = { base_key::kind::symbol, address->variable,
					    std::nullopt };
					return true;
				}
				if ( const auto* conversion
				    = std::get_if<ir::generic_to_space>( &value.operation ) )
				{
					return windowed(
					    conversion->address, conversion->space, key );
				}
				if ( const auto* conversion
				    = std::get_if<ir::space_to_generic>( &value.operation ) )
				{
					return windowed(
					    conversion->address, conversion->space, key );
				}
				return false;
			}

			[[nodiscard]] std::optional<std::uint64_t> literal(
			    ir::expression_id node ) const
			{
				return node.index < kernel_.expressions.size()
				    ? expressions_.literal( node )
				    : std::nullopt;
			}

			[[nodiscard]] bool flatten( ir::expression_id root,
			    std::vector<ir::expression_id>& terms, bool& negative ) const
			{
				std::vector<ir::expression_id> pending{ root };
				std::size_t steps = 0;
				while ( !pending.empty() )
				{
					if ( ++steps > max_term_steps )
					{
						return false;
					}
					auto node = pending.back();
					pending.pop_back();
					if ( node.index >= kernel_.expressions.size() )
					{
						return false;
					}
					node = indices::resolved( kernel_, plan_, node );
					if ( const auto* sum = std::get_if<ir::add>(
					         &kernel_.expressions[ node.index ].operation ) )
					{
						pending.push_back( sum->left );
						pending.push_back( sum->right );
						continue;
					}
					if ( const auto* difference = std::get_if<ir::subtract>(
					         &kernel_.expressions[ node.index ].operation ) )
					{
						// Subtraction disqualifies the offset, not the alias information.
						negative = true;
						pending.push_back( difference->left );
						pending.push_back( difference->right );
						continue;
					}
					terms.push_back( node );
					if ( terms.size() > max_terms )
					{
						return false;
					}
				}
				return !terms.empty();
			}

			[[nodiscard]] decomposition decompose(
			    ir::expression_id address, ir::width type )
			{
				decomposition result;
				if ( address.index >= kernel_.expressions.size() )
				{
					return result;
				}
				const auto bytes = field_bytes( type );
				if ( !bytes )
				{
					return result;
				}
				const auto root = indices::resolved( kernel_, plan_, address );
				if ( kernel_.expressions[ root.index ].type != ir::width::b64 )
				{
					return result;
				}
				std::vector<ir::expression_id> terms;
				bool negative = false;
				if ( !flatten( root, terms, negative ) )
				{
					poison( terms, result );
					return result;
				}
				std::vector<ir::expression_id> bases;
				std::uint64_t offset = 0;
				bool overflow = false;
				for ( const auto term : terms )
				{
					if ( const auto value = literal( term ) )
					{
						const auto sum = offset + *value;
						overflow = overflow || sum < offset;
						offset = sum;
					}
					else
					{
						bases.push_back( term );
					}
				}
				if ( bases.empty() )
				{
					return result;
				}
				if ( negative || bases.size() != 1 || overflow
				    || offset > max_record_end || offset % *bytes != 0 )
				{
					poison( bases, result );
					return result;
				}
				base_key key;
				if ( !stable( bases.front(), key ) )
				{
					return result;
				}
				if ( offset + *bytes > max_record_end )
				{
					result.poisoned.push_back( key );
					return result;
				}
				result.key = key;
				result.base = bases.front();
				result.offset = static_cast<std::uint32_t>( offset );
				return result;
			}

		private:
			[[nodiscard]] std::optional<ir::expression_id> substituted(
			    ir::expression_id id ) const
			{
				const auto* read = std::get_if<ir::variable_read>(
				    &kernel_.expressions[ id.index ].operation );
				if ( !read )
				{
					return std::nullopt;
				}
				if ( id.index < plan_.at_read.size() && plan_.at_read[ id.index ] )
				{
					return plan_.at_read[ id.index ];
				}
				if ( read->variable.index < plan_.at_variable.size() )
				{
					return plan_.at_variable[ read->variable.index ];
				}
				return std::nullopt;
			}

			[[nodiscard]] bool windowed(
			    ir::expression_id inner, ir::address_space window, base_key& key )
			{
				if ( !stable( inner, key ) || key.window )
				{
					return false;
				}
				key.window = window;
				return true;
			}

			void poison(
			    std::span<const ir::expression_id> terms, decomposition& result )
			{
				for ( const auto term : terms )
				{
					base_key key;
					if ( stable( term, key ) )
					{
						result.poisoned.push_back( key );
					}
				}
			}

			const ir::kernel& kernel_;
			const fold_plan& plan_;
			unsigned_expressions expressions_;
			std::vector<std::optional<std::size_t>> definitions_;
			std::vector<bool> defined_;
		};
	}

	std::optional<record_access> record_plan::lookup(
	    ir::expression_id address, ir::address_space space, ir::width type ) const
	{
		const auto key = std::tuple(
		    address.index, std::to_underlying( space ), std::to_underlying( type ) );
		const auto found = std::ranges::lower_bound(
		    entries_, key, {}, []( const entry& value ) { return value.observed.key(); } );
		if ( found == entries_.end() || found->observed.key() != key )
		{
			return std::nullopt;
		}
		return found->record;
	}

	record_plan records( const ir::kernel& kernel, const fold_plan& plan )
	{
		record_plan result;
		if ( kernel.statements.empty() || kernel.expressions.empty() )
		{
			return result;
		}
		if ( plan.effects.size() != kernel.statements.size()
		    || plan.removed.size() != kernel.statements.size()
		    || plan.at_read.size() != kernel.expressions.size()
		    || plan.at_variable.size() != kernel.variables.size() )
		{
			return result;
		}
		analyzer analysis( kernel, plan );

		struct observation
		{
			std::size_t position{};
			// The load expression, or nothing for a store statement.
			std::optional<ir::expression_id> site;
			ir::address_space space{};
			ir::width type{};
			ir::memory_type element{};
			ir::expression_id address{};
			std::optional<base_key> key;
			ir::expression_id base{};
			std::uint32_t offset{};
		};

		std::vector<observation> observations;
		std::vector<ir::expression_id> pending;
		std::vector<ir::expression_id> operands;
		for ( std::size_t statement = 0; statement < kernel.statements.size(); ++statement )
		{
			const auto& operation = kernel.statements[ statement ].operation;
			if ( const auto* store = std::get_if<ir::store>( &operation );
			    store && store->value.index < kernel.expressions.size() )
			{
				const auto type = kernel.expressions[ store->value.index ].type;
				if ( observable( store->space, store->access, store->hints, type ) )
				{
					observation observed;
					observed.position = statement;
					observed.space = store->space;
					observed.type = type;
					observed.element = store->element;
					observed.address = store->address;
					observations.push_back( observed );
				}
			}
			pending.assign( plan.effects[ statement ].roots.begin(),
			    plan.effects[ statement ].roots.end() );
			for ( std::size_t next = 0; next < pending.size(); ++next )
			{
				const auto id = pending[ next ];
				if ( id.index >= kernel.expressions.size() )
				{
					continue;
				}
				const auto& value = kernel.expressions[ id.index ];
				if ( const auto* load = std::get_if<ir::load>( &value.operation );
				    load
				    && observable(
				        load->space, load->access, load->hints, value.type ) )
				{
					observation observed;
					observed.position = statement;
					observed.site = id;
					observed.space = load->space;
					observed.type = value.type;
					observed.element = load->element;
					observed.address = load->address;
					observations.push_back( observed );
				}
				operands.clear();
				if ( children( value, operands ) )
				{
					pending.insert(
					    pending.end(), operands.begin(), operands.end() );
				}
			}
		}
		if ( observations.empty() )
		{
			return result;
		}
		// A folded load evaluates where its value is read, not where it was defined.
		const bool has_load = std::ranges::any_of( observations,
		    []( const observation& value ) { return value.site.has_value(); } );
		if ( has_load )
		{
			const auto positions = analysis.positions();
			for ( auto& observation : observations )
			{
				if ( !observation.site
				    || observation.site->index >= positions.size() )
				{
					continue;
				}
				const auto position = positions[ observation.site->index ];
				if ( position != unknown )
				{
					observation.position = position;
				}
			}
		}

		std::set<base_key::id> poisoned;
		for ( auto& observation : observations )
		{
			auto decomposition
			    = analysis.decompose( observation.address, observation.type );
			for ( auto& key : decomposition.poisoned )
			{
				poisoned.insert( key.identity() );
			}
			observation.key = decomposition.key;
			observation.base = decomposition.base;
			observation.offset = decomposition.offset;
		}

		struct group
		{
			base_key key;
			ir::address_space space{};
			std::vector<std::size_t> fields;
		};

		std::vector<group> groups;
		std::map<std::tuple<base_key::id, std::uint8_t>, std::size_t> group_of;
		std::map<base_key::id, std::vector<std::size_t>> accesses;
		for ( std::size_t index = 0; index < observations.size(); ++index )
		{
			const auto& observation = observations[ index ];
			if ( !observation.key )
			{
				continue;
			}
			const auto identity = observation.key->identity();
			accesses[ identity ].push_back( index );
			if ( poisoned.contains( identity ) )
			{
				continue;
			}
			const auto group_key
			    = std::tuple( identity, std::to_underlying( observation.space ) );
			auto found = group_of.find( group_key );
			if ( found == group_of.end() )
			{
				found = group_of.emplace( group_key, groups.size() ).first;
				group created;
				created.key = *observation.key;
				created.space = observation.space;
				groups.push_back( std::move( created ) );
			}
			groups[ found->second ].fields.push_back( index );
		}

		for ( const auto& group : groups )
		{
			const auto key_accesses = accesses.find( group.key.identity() );
			if ( key_accesses == accesses.end() )
			{
				continue;
			}
			// No path may bypass the definition and reach a field access.
			if ( group.key.which == base_key::kind::variable )
			{
				const auto definition = analysis.definition( group.key.index );
				if ( !definition )
				{
					continue;
				}
				std::size_t last = 0;
				bool ordered = true;
				for ( const auto index : key_accesses->second )
				{
					const auto position = observations[ index ].position;
					if ( position <= *definition )
					{
						ordered = false;
						break;
					}
					last = std::max( last, position );
				}
				if ( !ordered )
				{
					continue;
				}
				bool entered = false;
				for ( auto statement = *definition + 1;
				    statement <= last && !entered; ++statement )
				{
					entered = std::holds_alternative<ir::label>(
					    kernel.statements[ statement ].operation );
				}
				if ( entered )
				{
					continue;
				}
			}

			std::vector<const observation*> fields;
			fields.reserve( group.fields.size() );
			for ( const auto index : group.fields )
			{
				fields.push_back( &observations[ index ] );
			}
			std::ranges::sort( fields,
			    []( const observation* left, const observation* right )
			    { return left->offset < right->offset; } );

			std::vector<record_field> unique;
			unique.reserve( fields.size() );
			bool conflict = false;
			for ( const auto* field : fields )
			{
				if ( !unique.empty() && unique.back().offset == field->offset )
				{
					if ( unique.back().type != field->type
					    || unique.back().element != field->element )
					{
						conflict = true;
						break;
					}
					continue;
				}
				if ( !unique.empty()
				    && std::uint64_t{ unique.back().offset }
				            + bytes_of( unique.back().type )
				        > field->offset )
				{
					conflict = true;
					break;
				}
				unique.push_back( { field->offset, field->type, field->element } );
			}
			if ( conflict || unique.size() < 2 )
			{
				continue;
			}
			// Adjacent fields of uniform width suggest an array even if the
			// accesses use different PTX type classes.
			bool uniform = true;
			bool adjacent = false;
			for ( std::size_t index = 1; index < unique.size(); ++index )
			{
				if ( unique[ index ].type != unique.front().type )
				{
					uniform = false;
					break;
				}
				adjacent = adjacent
				    || unique[ index ].offset
				        == unique[ index - 1 ].offset
				            + bytes_of( unique[ index - 1 ].type );
			}
			if ( uniform && adjacent )
			{
				continue;
			}

			const auto layout = static_cast<std::uint32_t>( result.layouts.size() );
			result.layouts.push_back( { std::move( unique ) } );
			for ( const auto* field : fields )
			{
				result.entries_.push_back(
				    { { field->address, group.space, field->type },
				        { field->base, layout, field->offset } } );
			}
		}
		if ( result.entries_.empty() )
		{
			return result;
		}
		std::ranges::sort( result.entries_,
		    []( const record_plan::entry& left, const record_plan::entry& right )
		    { return left.observed.key() < right.observed.key(); } );
		result.entries_.erase(
		    std::ranges::unique( result.entries_, {},
		        []( const record_plan::entry& value ) { return value.observed.key(); } )
		        .begin(),
		    result.entries_.end() );
		return result;
	}
}
