#include "control_flow.hh"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <optional>
#include <span>
#include <utility>
#include <variant>
#include <vector>

namespace kerneldec::cuda::structure
{
	ir::comparison inverse( ir::comparison relation )
	{
		switch ( relation )
		{
		case ir::comparison::eq:
			return ir::comparison::ne;
		case ir::comparison::ne:
			return ir::comparison::eq;
		case ir::comparison::ult:
			return ir::comparison::uge;
		case ir::comparison::ule:
			return ir::comparison::ugt;
		case ir::comparison::ugt:
			return ir::comparison::ule;
		case ir::comparison::uge:
			return ir::comparison::ult;
		case ir::comparison::slt:
			return ir::comparison::sge;
		case ir::comparison::sle:
			return ir::comparison::sgt;
		case ir::comparison::sgt:
			return ir::comparison::sle;
		case ir::comparison::sge:
			return ir::comparison::slt;
		}
		std::unreachable();
	}

	namespace
	{
		constexpr std::size_t none = static_cast<std::size_t>( -1 );

		// Negating a float test swaps ordered and unordered relations:
		// `!le` is `gtu`, not `gt`, when either operand is NaN.
		ir::float_comparison floating_inverse( ir::float_comparison relation )
		{
			using enum ir::float_comparison;
			switch ( relation )
			{
			case eq:
				return neu;
			case ne:
				return equ;
			case lt:
				return geu;
			case le:
				return gtu;
			case gt:
				return leu;
			case ge:
				return ltu;
			case equ:
				return ne;
			case neu:
				return eq;
			case ltu:
				return ge;
			case leu:
				return gt;
			case gtu:
				return le;
			case geu:
				return lt;
			case num:
				return nan;
			case nan:
				return num;
			}
			std::unreachable();
		}

		enum class ending : std::uint8_t
		{
			fall,
			jump,
			conditional,
			// Ends with an unguarded return.
			exit,
		};

		struct block
		{
			std::size_t begin{};
			std::size_t end{};
			std::vector<ir::label_id> labels;
			ending kind{};
			std::size_t branch = none;
			std::size_t target = none;
			std::size_t next = none;
			// Targets of jump statements (indexed branches) in the block.
			std::vector<std::size_t> extra;
		};

		enum class follow_kind : std::uint8_t
		{
			block,
			end,
			// Nothing may fall off the end (loop bodies).
			none,
		};

		struct follow
		{
			follow_kind kind{};
			std::size_t block = none;

			bool operator==( const follow& ) const = default;
		};

		struct loop_frame
		{
			std::size_t header{};
			follow after;
		};

		// After Ramsey, "Beyond Relooper" (ICFP 2022). Place each block once:
		// nest single-predecessor blocks at their branch and place merges after
		// their immediate dominator. Irreducible edges retain gotos.
		class builder
		{
		public:
			builder( const ir::kernel& kernel, const fold_plan& plan )
			    : kernel_( kernel )
			    , statements_( kernel.statements )
			    , plan_( plan )
			    , effects_( plan.effects )
			    , removed_( plan.removed )
			{
			}

			structured_body run()
			{
				structured_body result;
				label_count_ = 0;
				for ( const auto& statement : statements_ )
				{
					if ( const auto* label
					    = std::get_if<ir::label>( &statement.operation ) )
					{
						label_count_
						    = std::max( label_count_, label->id.index + 1 );
					}
				}
				partition();
				if ( blocks_.empty() )
				{
					return result;
				}
				order();
				dominate();
				classify();
				tree( 0, result.nodes, { follow_kind::end } );
				result.irreducible = irreducible_;
				collect_targets( result.nodes, result.targets );
				std::ranges::sort( result.targets, {}, &ir::label_id::index );
				const auto duplicates = std::ranges::unique( result.targets );
				result.targets.erase( duplicates.begin(), duplicates.end() );
				// Recover counted loops before extracting tails: an enclosing
				// conditional may still supply the guard and initializer.
				simplify( result.nodes, result.targets, false );
				simplify( result.nodes, result.targets, true );
				return result;
			}

		private:
			static node leaf(
			    node_kind kind, std::size_t statement = 0, ir::label_id label = {} )
			{
				node result;
				result.kind = kind;
				result.statement = statement;
				result.label = label;
				return result;
			}

			bool jump_statement( std::size_t index ) const
			{
				return std::holds_alternative<ir::branch>(
				           statements_[ index ].operation )
				    || !effects_[ index ].targets.empty();
			}

			bool ends_block( std::size_t index ) const
			{
				const auto& statement = statements_[ index ];
				return jump_statement( index )
				    || ( !statement.guard
				        && std::holds_alternative<ir::return_statement>(
				            statement.operation ) );
			}

			void partition()
			{
				std::vector<std::size_t> label_blocks( label_count_, none );
				for ( std::size_t index = 0; index < statements_.size(); ++index )
				{
					const bool label = std::holds_alternative<ir::label>(
					    statements_[ index ].operation );
					const bool starts = index == 0 || ends_block( index - 1 )
					    || ( label
					        && !std::holds_alternative<ir::label>(
					            statements_[ index - 1 ].operation ) );
					if ( starts )
					{
						blocks_.emplace_back().begin = index;
					}
					auto& current = blocks_.back();
					current.end = index + 1;
					if ( label )
					{
						const auto id = std::get<ir::label>(
						    statements_[ index ].operation )
						                    .id;
						current.labels.push_back( id );
						label_blocks[ id.index ] = blocks_.size() - 1;
					}
				}
				for ( std::size_t index = 0; index < blocks_.size(); ++index )
				{
					auto& current = blocks_[ index ];
					const auto last = current.end - 1;
					const auto& statement = statements_[ last ];
					current.next
					    = index + 1 < blocks_.size() ? index + 1 : none;
					if ( const auto* branch
					    = std::get_if<ir::branch>( &statement.operation ) )
					{
						current.kind = statement.guard ? ending::conditional
						                               : ending::jump;
						current.branch = last;
						current.target
						    = label_blocks[ branch->target.index ];
					}
					else if ( !statement.guard
					    && std::holds_alternative<ir::return_statement>(
					        statement.operation ) )
					{
						current.kind = ending::exit;
					}
					for ( const auto target : effects_[ last ].targets )
					{
						if ( !std::holds_alternative<ir::branch>(
						         statement.operation ) )
						{
							current.extra.push_back(
							    label_blocks[ target.index ] );
						}
					}
				}
			}

			std::vector<std::size_t> successors( std::size_t index ) const
			{
				const auto& current = blocks_[ index ];
				std::vector<std::size_t> result = current.extra;
				switch ( current.kind )
				{
				case ending::jump:
					result.push_back( current.target );
					break;
				case ending::conditional:
					result.push_back( current.target );
					[[fallthrough]];
				case ending::fall:
					if ( current.next != none )
					{
						result.push_back( current.next );
					}
					break;
				case ending::exit:
					break;
				}
				return result;
			}

			// Prefer fallthrough in reverse postorder.
			void order()
			{
				rpo_.assign( blocks_.size(), none );
				std::vector<bool> visited( blocks_.size(), false );
				std::vector<std::size_t> postorder;
				std::vector<std::pair<std::size_t, std::vector<std::size_t>>> stack;
				visited[ 0 ] = true;
				stack.emplace_back( 0, successors( 0 ) );
				std::vector<std::size_t> cursor{ 0 };
				while ( !stack.empty() )
				{
					auto& [ current, next ] = stack.back();
					auto& position = cursor.back();
					if ( position < next.size() )
					{
						const auto successor = next[ position++ ];
						if ( !visited[ successor ] )
						{
							visited[ successor ] = true;
							auto following = successors( successor );
							stack.emplace_back(
							    successor, std::move( following ) );
							cursor.push_back( 0 );
						}
						continue;
					}
					postorder.push_back( current );
					stack.pop_back();
					cursor.pop_back();
				}
				order_.assign( postorder.rbegin(), postorder.rend() );
				for ( std::size_t index = 0; index < order_.size(); ++index )
				{
					rpo_[ order_[ index ] ] = index;
				}
			}

			bool reachable( std::size_t index ) const
			{
				return rpo_[ index ] != none;
			}

			// Cooper, Harvey, and Kennedy, "A Simple, Fast Dominance Algorithm".
			void dominate()
			{
				idom_.assign( blocks_.size(), none );
				std::vector<std::vector<std::size_t>> predecessors(
				    blocks_.size() );
				for ( const auto index : order_ )
				{
					for ( const auto successor : successors( index ) )
					{
						predecessors[ successor ].push_back( index );
					}
				}
				idom_[ 0 ] = 0;
				for ( bool changed = true; changed; )
				{
					changed = false;
					for ( const auto index : order_ )
					{
						if ( index == 0 )
						{
							continue;
						}
						std::size_t dominator = none;
						for ( const auto predecessor :
						    predecessors[ index ] )
						{
							if ( idom_[ predecessor ] == none )
							{
								continue;
							}
							dominator = dominator == none
							    ? predecessor
							    : intersect( predecessor, dominator );
						}
						if ( idom_[ index ] != dominator )
						{
							idom_[ index ] = dominator;
							changed = true;
						}
					}
				}
			}

			std::size_t intersect( std::size_t left, std::size_t right ) const
			{
				while ( left != right )
				{
					while ( rpo_[ left ] > rpo_[ right ] )
					{
						left = idom_[ left ];
					}
					while ( rpo_[ right ] > rpo_[ left ] )
					{
						right = idom_[ right ];
					}
				}
				return left;
			}

			bool dominates( std::size_t dominator, std::size_t index ) const
			{
				for ( ;; )
				{
					if ( index == dominator )
					{
						return true;
					}
					if ( index == 0 )
					{
						return false;
					}
					index = idom_[ index ];
				}
			}

			bool backward( std::size_t from, std::size_t to ) const
			{
				return rpo_[ to ] <= rpo_[ from ];
			}

			void classify()
			{
				std::vector<unsigned> forward( blocks_.size(), 0 );
				header_.assign( blocks_.size(), false );
				for ( const auto index : order_ )
				{
					for ( const auto successor : successors( index ) )
					{
						if ( backward( index, successor ) )
						{
							header_[ successor ] = header_[ successor ]
							    || dominates( successor, index );
						}
						else
						{
							++forward[ successor ];
						}
					}
					// Force indexed targets to be merges so they retain labels.
					for ( const auto target : blocks_[ index ].extra )
					{
						forward[ target ] += 2;
					}
				}
				merge_.assign( blocks_.size(), false );
				for ( std::size_t index = 0; index < blocks_.size(); ++index )
				{
					merge_[ index ] = forward[ index ] >= 2;
				}
				merges_.assign( blocks_.size(), {} );
				for ( const auto index : order_ )
				{
					if ( index != 0 && merge_[ index ] )
					{
						merges_[ idom_[ index ] ].push_back( index );
					}
				}
				for ( auto& children : merges_ )
				{
					std::ranges::sort( children,
					    [ & ]( std::size_t left, std::size_t right )
					    { return rpo_[ left ] > rpo_[ right ]; } );
				}
			}

			ir::label_id label_of( std::size_t index ) const
			{
				const auto& current = blocks_[ index ];
				return current.labels.empty()
				    ? ir::label_id{ label_count_
				          + static_cast<std::uint32_t>( index ) }
				    : current.labels.front();
			}

			void tree( std::size_t index, std::vector<node>& output, follow after )
			{
				if ( header_[ index ] )
				{
					auto loop = leaf( node_kind::loop );
					loops_.push_back( { index, after } );
					within( index, merges_[ index ], loop.first,
					    { follow_kind::none } );
					loops_.pop_back();
					output.push_back( std::move( loop ) );
					return;
				}
				within( index, merges_[ index ], output, after );
			}

			void within( std::size_t index, std::span<const std::size_t> merges,
			    std::vector<node>& output, follow after )
			{
				if ( !merges.empty() )
				{
					within( index, merges.subspan( 1 ), output,
					    { follow_kind::block, merges.front() } );
					tree( merges.front(), output, after );
					return;
				}
				const auto& current = blocks_[ index ];
				if ( current.labels.empty() )
				{
					output.push_back(
					    leaf( node_kind::label, 0, label_of( index ) ) );
				}
				for ( const auto label : current.labels )
				{
					output.push_back( leaf( node_kind::label, 0, label ) );
				}
				for ( auto statement = current.begin; statement < current.end;
				    ++statement )
				{
					if ( statement != current.branch && !removed_[ statement ]
					    && !std::holds_alternative<ir::label>(
					        statements_[ statement ].operation ) )
					{
						output.push_back(
						    leaf( node_kind::statement, statement ) );
					}
				}
				switch ( current.kind )
				{
				case ending::fall:
					edge( index, current.next, output, after );
					break;
				case ending::jump:
					edge( index, current.target, output, after );
					break;
				case ending::conditional:
				{
					auto choice = leaf( node_kind::conditional );
					choice.test = { current.branch, false };
					edge( index, current.target, choice.first, after, true );
					edge( index, current.next, choice.second, after, true );
					output.push_back( std::move( choice ) );
					break;
				}
				case ending::exit:
					break;
				}
			}

			// A block whose only rendered statement is an unguarded return.
			std::optional<std::size_t> return_block( std::size_t index ) const
			{
				const auto& current = blocks_[ index ];
				if ( current.kind != ending::exit )
				{
					return std::nullopt;
				}
				std::optional<std::size_t> result;
				for ( auto statement = current.begin; statement < current.end;
				    ++statement )
				{
					if ( removed_[ statement ]
					    || std::holds_alternative<ir::label>(
					        statements_[ statement ].operation ) )
					{
						continue;
					}
					if ( result )
					{
						return std::nullopt;
					}
					result = statement;
				}
				return result;
			}

			// Conditional `arm`s prefer an early return to falling through to one.
			void edge( std::size_t from, std::size_t to, std::vector<node>& output,
			    follow after, bool arm = false )
			{
				if ( to == none )
				{
					if ( after.kind != follow_kind::end
					    || !kernel_.results.empty() )
					{
						output.push_back( leaf( node_kind::exit ) );
					}
					return;
				}
				if ( backward( from, to ) && dominates( to, from ) )
				{
					if ( !loops_.empty() && loops_.back().header == to )
					{
						output.push_back(
						    leaf( node_kind::continue_loop ) );
					}
					else
					{
						output.push_back(
						    leaf( node_kind::jump, 0, label_of( to ) ) );
					}
					return;
				}
				if ( merge_[ to ] || backward( from, to ) )
				{
					const auto exit = return_block( to );
					if ( exit && arm )
					{
						output.push_back(
						    leaf( node_kind::statement, *exit ) );
						return;
					}
					if ( after == follow{ follow_kind::block, to } )
					{
						return;
					}
					if ( exit )
					{
						output.push_back(
						    leaf( node_kind::statement, *exit ) );
						return;
					}
					if ( !loops_.empty()
					    && loops_.back().after
					        == follow{ follow_kind::block, to } )
					{
						output.push_back( leaf( node_kind::break_loop ) );
						return;
					}
					irreducible_ = irreducible_ || backward( from, to );
					output.push_back(
					    leaf( node_kind::jump, 0, label_of( to ) ) );
					return;
				}
				tree( to, output, after );
			}

			void collect_targets( const std::vector<node>& nodes,
			    std::vector<ir::label_id>& targets ) const
			{
				for ( const auto& item : nodes )
				{
					if ( item.kind == node_kind::jump )
					{
						targets.push_back( item.label );
					}
					else if ( item.kind == node_kind::statement )
					{
						const auto& jumps
						    = effects_[ item.statement ].targets;
						targets.insert(
						    targets.end(), jumps.begin(), jumps.end() );
					}
					collect_targets( item.first, targets );
					collect_targets( item.second, targets );
				}
			}

			static bool only( const std::vector<node>& nodes, node_kind kind )
			{
				return nodes.size() == 1 && nodes.front().kind == kind;
			}

			bool jumps_away( const std::vector<node>& nodes ) const
			{
				if ( nodes.empty() )
				{
					return false;
				}
				const auto& last = nodes.back();
				switch ( last.kind )
				{
				case node_kind::break_loop:
				case node_kind::continue_loop:
				case node_kind::jump:
				case node_kind::exit:
					return true;
				case node_kind::statement:
				{
					const auto& statement = statements_[ last.statement ];
					return !statement.guard
					    && std::holds_alternative<ir::return_statement>(
					        statement.operation );
				}
				case node_kind::conditional:
					return jumps_away( last.first )
					    && jumps_away( last.second );
				default:
					return false;
				}
			}

			// Do not count transfers belonging to nested loops.
			static std::size_t transfers( std::span<const node> nodes, node_kind kind )
			{
				std::size_t result = 0;
				for ( const auto& item : nodes )
				{
					if ( item.kind == kind )
					{
						++result;
					}
					else if ( item.kind == node_kind::conditional )
					{
						result += transfers( item.first, kind )
						    + transfers( item.second, kind );
					}
				}
				return result;
			}

			static std::size_t continues( std::span<const node> nodes )
			{
				return transfers( nodes, node_kind::continue_loop );
			}

			static void drop_trailing_continue( std::vector<node>& nodes )
			{
				if ( nodes.empty() )
				{
					return;
				}
				if ( nodes.back().kind == node_kind::continue_loop )
				{
					nodes.pop_back();
				}
				else if ( nodes.back().kind == node_kind::conditional )
				{
					drop_trailing_continue( nodes.back().first );
					drop_trailing_continue( nodes.back().second );
				}
			}

			static void negate( node& choice )
			{
				choice.test.negated = !choice.test.negated;
				std::swap( choice.first, choice.second );
			}

			// A do-while would make every other continue evaluate the latch too.
			void shape_loop( node& loop ) const
			{
				if ( loop.loop != loop_kind::infinite )
				{
					return;
				}
				auto& body = loop.first;
				if ( body.size() >= 2 && body.back().kind == node_kind::break_loop )
				{
					auto& last = body[ body.size() - 2 ];
					if ( last.kind == node_kind::conditional
					    && only( last.first, node_kind::continue_loop )
					    && last.second.empty() && continues( body ) == 1 )
					{
						loop.loop = loop_kind::post_test;
						loop.test = last.test;
						body.resize( body.size() - 2 );
						return;
					}
				}
				if ( !body.empty() && body.front().kind == node_kind::conditional )
				{
					auto& first = body.front();
					if ( only( first.first, node_kind::break_loop ) )
					{
						negate( first );
					}
					if ( only( first.second, node_kind::break_loop ) )
					{
						loop.loop = loop_kind::pre_test;
						loop.test = first.test;
						auto rest = std::move( first.first );
						rest.insert( rest.end(),
						    std::make_move_iterator( body.begin() + 1 ),
						    std::make_move_iterator( body.end() ) );
						body = std::move( rest );
						drop_trailing_continue( body );
						return;
					}
				}
				drop_trailing_continue( body );
				if ( !body.empty() && body.back().kind == node_kind::conditional
				    && only( body.back().first, node_kind::break_loop )
				    && body.back().second.empty() && continues( body ) == 0 )
				{
					loop.loop = loop_kind::post_test;
					loop.test = body.back().test;
					loop.test.negated = !loop.test.negated;
					body.pop_back();
				}
			}

			// A break elsewhere would incorrectly execute the extracted tail.
			void extract_tail( std::vector<node>& nodes, std::size_t index ) const
			{
				auto& loop = nodes[ index ];
				auto& body = loop.first;
				if ( loop.loop != loop_kind::infinite || body.empty()
				    || body.front().kind != node_kind::conditional )
				{
					return;
				}
				auto& head = body.front();
				if ( !head.second.empty() || !jumps_away( head.first )
				    || continues( head.first ) != 0
				    || transfers( body, node_kind::break_loop ) != 0 )
				{
					return;
				}
				loop.loop = loop_kind::pre_test;
				loop.test = head.test;
				loop.test.negated = !loop.test.negated;
				auto tail = std::move( head.first );
				body.erase( body.begin() );
				drop_trailing_continue( body );
				nodes.insert(
				    nodes.begin() + static_cast<std::ptrdiff_t>( index ) + 1,
				    std::make_move_iterator( tail.begin() ),
				    std::make_move_iterator( tail.end() ) );
			}

			std::optional<ir::expression_id> replacement(
			    std::size_t statement, std::uint32_t variable ) const
			{
				for ( const auto& site : plan_.at_statement )
				{
					if ( site.statement == statement
					    && site.variable == variable )
					{
						return site.value;
					}
				}
				return plan_.at_variable[ variable ];
			}

			std::optional<ir::expression_id> replacement( condition test ) const
			{
				return replacement( test.statement,
				    statements_[ test.statement ].guard->predicate.index );
			}

			std::optional<ir::compare> comparison( condition test ) const
			{
				const auto value = replacement( test );
				const auto* relation = value
				    ? std::get_if<ir::compare>(
				          &kernel_.expressions[ value->index ].operation )
				    : nullptr;
				if ( !relation )
				{
					return std::nullopt;
				}
				auto result = *relation;
				if ( statements_[ test.statement ].guard->negated != test.negated )
				{
					result.relation = inverse( result.relation );
				}
				return result;
			}

			// Matching register numbers alone are insufficient: a particular read
			// may have absorbed a load or another expression from its own block.
			bool same_operand( ir::expression_id a, ir::expression_id b ) const
			{
				const auto& left = kernel_.expressions[ a.index ];
				const auto& right = kernel_.expressions[ b.index ];
				if ( left.type != right.type || plan_.at_read[ a.index ]
				    || plan_.at_read[ b.index ] )
				{
					return false;
				}
				if ( const auto* read
				    = std::get_if<ir::variable_read>( &left.operation ) )
				{
					const auto* other
					    = std::get_if<ir::variable_read>( &right.operation );
					return other && read->variable == other->variable;
				}
				if ( const auto* parameter
				    = std::get_if<ir::parameter_read>( &left.operation ) )
				{
					const auto* other
					    = std::get_if<ir::parameter_read>( &right.operation );
					return other && parameter->parameter == other->parameter;
				}
				if ( const auto* builtin
				    = std::get_if<ir::builtin_read>( &left.operation ) )
				{
					const auto* other
					    = std::get_if<ir::builtin_read>( &right.operation );
					return other && launch_value( builtin->kind )
					    && builtin->kind == other->kind
					    && builtin->component == other->component
					    && builtin->index == other->index;
				}
				const auto* value = std::get_if<ir::constant>( &left.operation );
				const auto* other = std::get_if<ir::constant>( &right.operation );
				return value && other && value->value == other->value;
			}

			bool same_test( condition entry, condition latch ) const
			{
				const auto& a = *statements_[ entry.statement ].guard;
				const auto& b = *statements_[ latch.statement ].guard;
				const bool invert = ( a.negated != entry.negated )
				    != ( b.negated != latch.negated );
				const auto first = replacement( entry );
				const auto last = replacement( latch );
				if ( !first || !last )
				{
					return !first && !last && !invert
					    && a.predicate == b.predicate;
				}
				const auto* left = std::get_if<ir::compare>(
				    &kernel_.expressions[ first->index ].operation );
				const auto* right = std::get_if<ir::compare>(
				    &kernel_.expressions[ last->index ].operation );
				return left && right
				    && ( invert ? inverse( left->relation ) : left->relation )
				    == right->relation
				    && same_operand( left->left, right->left )
				    && same_operand( left->right, right->right );
			}

			const ir::assign* assignment( const node& item ) const
			{
				if ( item.kind != node_kind::statement
				    || statements_[ item.statement ].guard )
				{
					return nullptr;
				}
				return std::get_if<ir::assign>(
				    &statements_[ item.statement ].operation );
			}

			// Use width-masked bits so adjusting a strict threshold across
			// signed zero is defined even for 64-bit operands.
			using predicate = std::pair<ir::comparison, std::uint64_t>;

			static ir::comparison swapped( ir::comparison relation )
			{
				using enum ir::comparison;
				switch ( relation )
				{
				case eq:
				case ne:
					return relation;
				case ult:
					return ugt;
				case ule:
					return uge;
				case ugt:
					return ult;
				case uge:
					return ule;
				case slt:
					return sgt;
				case sle:
					return sge;
				case sgt:
					return slt;
				case sge:
					return sle;
				}
				std::unreachable();
			}

			static std::optional<predicate> canonical(
			    ir::comparison relation, ir::width width, std::uint64_t value )
			{
				using enum ir::comparison;
				if ( relation == eq || relation == ne )
				{
					return predicate{ relation, value };
				}
				const auto sign = std::uint64_t{ 1 }
				    << ( ir::bit_count( width ) - 1 );
				const auto mask = sign | ( sign - 1 );
				const bool signed_order = relation == slt || relation == sle
				    || relation == sgt || relation == sge;
				const auto minimum = signed_order ? sign : 0;
				const auto maximum = mask ^ minimum;
				const bool less = relation == slt || relation == sle
				    || relation == ult || relation == ule;
				if ( relation == sle || relation == sge || relation == ule
				    || relation == uge )
				{
					if ( value == ( less ? maximum : minimum ) )
					{
						return std::nullopt;
					}
					value = ( less ? value + 1 : value - 1 ) & mask;
				}
				if ( !signed_order && value == ( less ? 1u : 0u ) )
				{
					return predicate{ less ? eq : ne, 0 };
				}
				return predicate{
				    signed_order ? ( less ? slt : sgt ) : ( less ? ult : ugt ),
				    value };
			}

			static bool launch_value( ir::builtin kind )
			{
				return kind == ir::builtin::thread_index
				    || kind == ir::builtin::block_index
				    || kind == ir::builtin::block_dimension
				    || kind == ir::builtin::grid_dimension;
			}

			// A saved result is reusable if unchanged between guard and latch.
			// Never assume two loads return the same value.
			std::optional<ir::expression_id> stable_operand( ir::expression_id id,
			    ir::variable_id counter, std::span<const node> pre = {} ) const
			{
				for ( ;; )
				{
					const auto& op = kernel_.expressions[ id.index ].operation;
					if ( const auto* read
					    = std::get_if<ir::variable_read>( &op ) )
					{
						if ( const auto value
						    = folded_read( id, read->variable ) )
						{
							id = *value;
							continue;
						}
						if ( read->variable == counter
						    || std::ranges::any_of( pre,
						        [ & ]( const node& item )
						        {
							        return assignment( item )
							                   ->destination
							            == read->variable;
						        } ) )
						{
							return std::nullopt;
						}
						return id;
					}
					const auto* builtin = std::get_if<ir::builtin_read>( &op );
					if ( std::holds_alternative<ir::constant>( op )
					    || std::holds_alternative<ir::parameter_read>( op )
					    || ( builtin && launch_value( builtin->kind ) ) )
					{
						return id;
					}
					return std::nullopt;
				}
			}

			bool same_cutoff( ir::expression_id left, ir::comparison a,
			    ir::expression_id right, ir::comparison b ) const
			{
				const auto& value = kernel_.expressions[ left.index ];
				const auto* x = std::get_if<ir::constant>( &value.operation );
				const auto* y = std::get_if<ir::constant>(
				    &kernel_.expressions[ right.index ].operation );
				if ( !x || !y )
				{
					return false;
				}
				const auto expected = canonical( a, value.type, x->value );
				return expected && canonical( b, value.type, y->value ) == expected;
			}

			bool matches_initial( condition entry, const ir::compare& latch,
			    bool counter_left, const ir::assign& init,
			    std::span<const node> pre = {} ) const
			{
				const auto guard = comparison( entry );
				if ( !guard )
				{
					return false;
				}
				const auto stable = [ & ]( ir::expression_id id )
				{ return stable_operand( id, init.destination, pre ); };
				const auto left = stable( counter_left ? init.value : latch.left );
				const auto right
				    = stable( counter_left ? latch.right : init.value );
				const auto a = stable( guard->left );
				const auto b = stable( guard->right );
				if ( !left || !right || !a || !b )
				{
					return false;
				}
				// Strict and inclusive tests can agree at adjacent literal cutoffs.
				const auto matches
				    = [ & ]( ir::expression_id x, ir::expression_id y,
				          ir::comparison relation )
				{
					const bool first = same_operand( *left, x );
					const bool second = same_operand( *right, y );
					return ( first && second && latch.relation == relation )
					    || ( first
					        && same_cutoff(
					            *right, latch.relation, y, relation ) )
					    || ( second
					        && same_cutoff( *left, swapped( latch.relation ), x,
					            swapped( relation ) ) );
				};
				return matches( *a, *b, guard->relation )
				    || matches( *b, *a, swapped( guard->relation ) );
			}

			struct interval
			{
				std::uint64_t lo{};
				std::uint64_t hi{};
			};

			static std::uint64_t maximum( ir::width type )
			{
				const auto bits = ir::bit_count( type );
				return bits >= 64 ? ~std::uint64_t{}
				                  : ( std::uint64_t{ 1 } << bits ) - 1;
			}

			// Range proofs must count even folded writes.
			std::size_t unique_write( ir::variable_id variable )
			{
				constexpr auto multiple = none - 1;
				if ( definitions_.empty() )
				{
					definitions_.resize( kernel_.variables.size(), none );
					for ( std::size_t index = 0; index < effects_.size();
					    ++index )
					{
						for ( const auto destination :
						    effects_[ index ].writes )
						{
							auto& slot = definitions_[ destination ];
							slot = slot == none ? index : multiple;
						}
					}
					for ( const auto& redirect : plan_.redirects )
					{
						definitions_[ redirect.to ] = multiple;
					}
				}
				const auto index = definitions_[ variable.index ];
				return index == multiple ? none : index;
			}

			struct facts
			{
				std::span<const node> pre;
				std::optional<ir::variable_id> variable;
				interval allowed;
			};

			facts guard_facts( const ir::compare& guard, std::span<const node> pre )
			{
				const bool swap = std::holds_alternative<ir::constant>(
				    kernel_.expressions[ guard.left.index ].operation );
				const auto id = swap ? guard.right : guard.left;
				const auto& operand = kernel_.expressions[ id.index ];
				const auto* read
				    = std::get_if<ir::variable_read>( &operand.operation );
				const auto* literal = std::get_if<ir::constant>( &kernel_
				        .expressions[ ( swap ? guard.left : guard.right ).index ]
				        .operation );
				facts result{ pre, std::nullopt, {} };
				if ( !read || !literal || plan_.at_read[ id.index ]
				    || plan_.at_variable[ read->variable.index ]
				    || unique_write( read->variable ) == none
				    || std::ranges::contains(
				        pre, unique_write( read->variable ), &node::statement ) )
				{
					return result;
				}
				const auto test
				    = canonical( swap ? swapped( guard.relation ) : guard.relation,
				        operand.type, literal->value );
				if ( !test )
				{
					return result;
				}
				const auto [ relation, k ] = *test;
				const auto limit = maximum( operand.type );
				using enum ir::comparison;
				if ( relation == eq )
				{
					result.allowed = { k, k };
				}
				else if ( relation == ne && k == 0 )
				{
					result.allowed = { 1, limit };
				}
				else if ( relation == ult && k != 0 )
				{
					result.allowed = { 0, k - 1 };
				}
				else if ( relation == ugt && k != limit )
				{
					result.allowed = { k + 1, limit };
				}
				else
				{
					return result;
				}
				result.variable = read->variable;
				return result;
			}

			std::optional<ir::expression_id> folded_read(
			    ir::expression_id id, ir::variable_id variable ) const
			{
				return plan_.at_read[ id.index ]
				    ? plan_.at_read[ id.index ]
				    : plan_.at_variable[ variable.index ];
			}

			// Follow value definitions only for bounds, not when checking whether
			// an expression is safe to evaluate on a previously skipped path.
			interval range( ir::expression_id id, const facts& known,
			    std::span<ir::expression_id> path, std::size_t depth = 0 )
			{
				const auto& value = kernel_.expressions[ id.index ];
				const auto& op = value.operation;
				const interval full{ 0, maximum( value.type ) };
				if ( depth == path.size()
				    || std::ranges::contains( path.first( depth ), id ) )
				{
					return full;
				}
				path[ depth ] = id;
				const auto operand = [ & ]( ir::expression_id child )
				{ return range( child, known, path, depth + 1 ); };
				if ( const auto* literal = std::get_if<ir::constant>( &op ) )
				{
					return { literal->value, literal->value };
				}
				if ( const auto* read = std::get_if<ir::variable_read>( &op ) )
				{
					if ( const auto folded = folded_read( id, read->variable ) )
					{
						return operand( *folded );
					}
					auto bounds = full;
					const auto index = unique_write( read->variable );
					if ( index != none && !statements_[ index ].guard )
					{
						if ( const auto* assign = std::get_if<ir::assign>(
						         &statements_[ index ].operation ) )
						{
							const auto position = std::ranges::find(
							    known.pre, index, &node::statement );
							if ( position != known.pre.end() )
							{
								auto earlier = known;
								earlier.pre = known.pre.first(
								    static_cast<std::size_t>(
								        position
								        - known.pre.begin() ) );
								bounds = range( assign->value,
								    earlier, path, depth + 1 );
							}
							else
							{
								// Outside definitions may precede the guard or not
								// have executed yet (value-initialized register).
								bounds.hi = range( assign->value,
								    {}, path, depth + 1 )
								                .hi;
							}
						}
					}
					if ( known.variable == read->variable )
					{
						const interval narrowed{
						    std::max( bounds.lo, known.allowed.lo ),
						    std::min( bounds.hi, known.allowed.hi ) };
						if ( narrowed.lo <= narrowed.hi )
						{
							return narrowed;
						}
					}
					return bounds;
				}
				if ( const auto* extend = std::get_if<ir::zero_extend>( &op ) )
				{
					return operand( extend->value );
				}
				if ( const auto* truncate = std::get_if<ir::truncate>( &op ) )
				{
					const auto input = operand( truncate->value );
					return input.hi <= full.hi ? input : full;
				}
				if ( const auto* mask = std::get_if<ir::bitwise_and>( &op ) )
				{
					return { 0,
					    std::min( operand( mask->left ).hi,
					        operand( mask->right ).hi ) };
				}
				if ( const auto* shift
				    = std::get_if<ir::shift_right_logical>( &op ) )
				{
					const auto* amount = std::get_if<ir::constant>(
					    &kernel_.expressions[ shift->amount.index ].operation );
					if ( amount && amount->value < ir::bit_count( value.type ) )
					{
						const auto input = operand( shift->value );
						return { input.lo >> amount->value,
						    input.hi >> amount->value };
					}
				}
				if ( const auto* add = std::get_if<ir::add>( &op ) )
				{
					const auto a = operand( add->left );
					const auto b = operand( add->right );
					if ( a.hi <= full.hi - b.hi )
					{
						return { a.lo + b.lo, a.hi + b.hi };
					}
				}
				if ( const auto* multiply = std::get_if<ir::multiply>( &op ) )
				{
					const auto a = operand( multiply->left );
					const auto b = operand( multiply->right );
					if ( b.hi == 0 || a.hi <= full.hi / b.hi )
					{
						return { a.lo * b.lo, a.hi * b.hi };
					}
				}
				if ( const auto* subtract = std::get_if<ir::subtract>( &op ) )
				{
					const auto a = operand( subtract->left );
					const auto b = operand( subtract->right );
					if ( a.lo >= b.hi )
					{
						return { a.lo - b.hi, a.hi - b.lo };
					}
				}
				return full;
			}

			bool proves( const ir::compare& latch, const ir::assign& init,
			    const facts& known, bool expected )
			{
				std::array<ir::expression_id, 16> path;
				const auto bounds = [ & ]( ir::expression_id id )
				{
					const auto* read = std::get_if<ir::variable_read>(
					    &kernel_.expressions[ id.index ].operation );
					if ( read && read->variable == init.destination
					    && !plan_.at_read[ id.index ] )
					{
						id = init.value;
					}
					return range( id, known, path );
				};
				auto a = bounds( latch.left );
				auto b = bounds( latch.right );
				const auto relation
				    = expected ? latch.relation : inverse( latch.relation );
				using enum ir::comparison;
				if ( relation == slt || relation == sle || relation == sgt
				    || relation == sge )
				{
					// Flipping the sign bit maps signed order to unsigned
					// order, except that an interval spanning zero splits.
					const auto sign = std::uint64_t{ 1 }
					    << ( ir::bit_count(
					             kernel_.expressions[ latch.left.index ].type )
					           - 1 );
					if ( ( a.lo < sign && a.hi >= sign )
					    || ( b.lo < sign && b.hi >= sign ) )
					{
						return false;
					}
					a = { a.lo ^ sign, a.hi ^ sign };
					b = { b.lo ^ sign, b.hi ^ sign };
				}
				switch ( relation )
				{
				case eq:
					return a.lo == a.hi && a.lo == b.lo && b.lo == b.hi;
				case ne:
					return a.hi < b.lo || b.hi < a.lo;
				case slt:
				case ult:
					return a.hi < b.lo;
				case sle:
				case ule:
					return a.hi <= b.lo;
				case sgt:
				case ugt:
					return a.lo > b.hi;
				case sge:
				case uge:
					return a.lo >= b.hi;
				}
				std::unreachable();
			}

			bool speculative( ir::expression_id id, std::span<const node> pending,
			    unsigned depth = 0 ) const
			{
				if ( depth == 16 )
				{
					return false;
				}
				const auto& op = kernel_.expressions[ id.index ].operation;
				const auto safe = [ & ]( ir::expression_id child )
				{ return speculative( child, pending, depth + 1 ); };
				if ( const auto* read = std::get_if<ir::variable_read>( &op ) )
				{
					if ( const auto folded = folded_read( id, read->variable ) )
					{
						return safe( *folded );
					}
					// A skipped iteration must not seed a loop-carried pre value.
					return std::ranges::none_of( pending,
					    [ & ]( const node& item )
					    {
						    return assignment( item )->destination
						        == read->variable;
					    } );
				}
				if ( const auto* extend = std::get_if<ir::zero_extend>( &op ) )
				{
					return safe( extend->value );
				}
				if ( const auto* truncate = std::get_if<ir::truncate>( &op ) )
				{
					return safe( truncate->value );
				}
				if ( const auto* shift
				    = std::get_if<ir::shift_right_logical>( &op ) )
				{
					return safe( shift->value ) && safe( shift->amount );
				}
				const auto binary = [ & ]( const auto* operation )
				{
					return operation && safe( operation->left )
					    && safe( operation->right );
				};
				return std::holds_alternative<ir::constant>( op )
				    || std::holds_alternative<ir::parameter_read>( op )
				    || binary( std::get_if<ir::add>( &op ) )
				    || binary( std::get_if<ir::subtract>( &op ) )
				    || binary( std::get_if<ir::multiply>( &op ) )
				    || binary( std::get_if<ir::bitwise_and>( &op ) );
			}

			static void mark_subtree( const node& item, std::vector<bool>& inside )
			{
				if ( item.kind == node_kind::statement )
				{
					inside[ item.statement ] = true;
				}
				if ( item.kind == node_kind::conditional
				    || ( item.kind == node_kind::loop
				        && item.loop != loop_kind::infinite ) )
				{
					inside[ item.test.statement ] = true;
				}
				if ( item.kind == node_kind::loop
				    && item.loop == loop_kind::counted )
				{
					inside[ item.statement ] = true;
					inside[ item.step ] = true;
				}
				for ( const auto& child : item.first )
				{
					mark_subtree( child, inside );
				}
				for ( const auto& child : item.second )
				{
					mark_subtree( child, inside );
				}
			}

			// Moving a guarded init into a for header also executes it on the
			// zero-trip path. Check rendered uses, including folded expressions.
			bool local_counter( ir::variable_id counter, std::size_t init,
			    condition test, std::span<const node> body ) const
			{
				// An implicit exit has no statement but returns all results.
				if ( std::ranges::contains( kernel_.results, counter ) )
				{
					return false;
				}
				std::vector<bool> inside( statements_.size() );
				inside[ test.statement ] = true;
				for ( const auto& item : body )
				{
					mark_subtree( item, inside );
				}
				std::vector<ir::expression_id> pending;
				for ( std::size_t index = 0; index < statements_.size(); ++index )
				{
					if ( removed_[ index ] || index == init || inside[ index ] )
					{
						continue;
					}
					const auto& current = statements_[ index ];
					const auto& effect = effects_[ index ];
					const auto reads_counter = [ & ]( ir::variable_id variable )
					{
						if ( const auto value
						    = replacement( index, variable.index ) )
						{
							pending.push_back( *value );
							return false;
						}
						return variable == counter;
					};
					if ( ( current.guard
					         && reads_counter( current.guard->predicate ) )
					    || ( std::holds_alternative<ir::return_statement>(
					             current.operation )
					        && std::ranges::any_of(
					            kernel_.results, reads_counter ) )
					    || std::ranges::contains(
					        effect.reads, counter.index ) )
					{
						return false;
					}
					for ( auto variable : effect.writes )
					{
						for ( const auto& redirect : plan_.redirects )
						{
							if ( redirect.statement == index
							    && redirect.from == variable )
							{
								variable = redirect.to;
								break;
							}
						}
						if ( variable == counter.index )
						{
							return false;
						}
					}
					pending.insert( pending.end(), effect.roots.begin(),
					    effect.roots.end() );
					while ( !pending.empty() )
					{
						const auto id = pending.back();
						pending.pop_back();
						const auto& value = kernel_.expressions[ id.index ];
						const auto* read = std::get_if<ir::variable_read>(
						    &value.operation );
						if ( !read )
						{
							static_cast<void>(
							    children( value, pending ) );
						}
						else if ( const auto folded
						    = plan_.at_read[ id.index ] )
						{
							pending.push_back( *folded );
						}
						else if ( const auto propagated
						    = plan_.at_variable[ read->variable.index ] )
						{
							pending.push_back( *propagated );
						}
						else if ( read->variable == counter )
						{
							return false;
						}
					}
				}
				return true;
			}

			bool counter_read( ir::expression_id id, ir::variable_id counter ) const
			{
				const auto* read = std::get_if<ir::variable_read>(
				    &kernel_.expressions[ id.index ].operation );
				return read && read->variable == counter
				    && !plan_.at_read[ id.index ];
			}

			bool increments( const ir::assign& step, ir::variable_id counter ) const
			{
				if ( step.destination != counter )
				{
					return false;
				}
				auto value = step.value;
				if ( std::holds_alternative<ir::variable_read>(
				         kernel_.expressions[ value.index ].operation )
				    && plan_.at_read[ value.index ] )
				{
					value = *plan_.at_read[ value.index ];
				}
				const auto& operation
				    = kernel_.expressions[ value.index ].operation;
				const auto update = [ & ]( const auto* binary )
				{
					return binary && counter_read( binary->left, counter )
					    && stable_operand( binary->right, counter );
				};
				return update( std::get_if<ir::add>( &operation ) )
				    || update( std::get_if<ir::subtract>( &operation ) );
			}

			// Keep both assignments intact. The update must run on every
			// back edge, and the header must still test the updated register.
			bool countable( const node& before, std::span<const node> body,
			    condition test, std::optional<condition> entry,
			    bool guarded_init ) const
			{
				if ( body.empty() )
				{
					return false;
				}
				const auto* initial = assignment( before );
				const auto* step = assignment( body.back() );
				if ( !initial || !step || initial->destination != step->destination
				    || !stable_operand( initial->value, step->destination )
				    || !increments( *step, step->destination )
				    || continues( body ) != 0 )
				{
					return false;
				}
				const auto relation = comparison( test );
				if ( !relation
				    || counter_read( relation->left, step->destination )
				        == counter_read( relation->right, step->destination ) )
				{
					return false;
				}
				if ( entry
				    && !matches_initial( *entry, *relation,
				        counter_read( relation->left, step->destination ),
				        *initial ) )
				{
					return false;
				}
				return !guarded_init
				    || local_counter(
				        step->destination, before.statement, test, body );
			}

			static void make_counted( const node& before, node& loop )
			{
				loop.loop = loop_kind::counted;
				loop.statement = before.statement;
				loop.step = loop.first.back().statement;
				loop.first.pop_back();
			}

			std::optional<ir::float_compare> float_comparison( condition test ) const
			{
				const auto value = replacement( test );
				const auto* relation = value
				    ? std::get_if<ir::float_compare>(
				          &kernel_.expressions[ value->index ].operation )
				    : nullptr;
				if ( !relation )
				{
					return std::nullopt;
				}
				auto result = *relation;
				if ( statements_[ test.statement ].guard->negated != test.negated )
				{
					result.relation = floating_inverse( result.relation );
				}
				return result;
			}

			ir::expression_id resolved( ir::expression_id id ) const
			{
				for ( unsigned depth = 0; depth < 16; ++depth )
				{
					const auto* read = std::get_if<ir::variable_read>(
					    &kernel_.expressions[ id.index ].operation );
					if ( !read )
					{
						break;
					}
					const auto folded = folded_read( id, read->variable );
					if ( !folded )
					{
						break;
					}
					id = *folded;
				}
				return id;
			}

			// Compare only pure conversion chains after resolving site-specific folds.
			bool same_value(
			    ir::expression_id a, ir::expression_id b, unsigned depth = 0 ) const
			{
				if ( depth == 16 )
				{
					return false;
				}
				a = resolved( a );
				b = resolved( b );
				const auto& left = kernel_.expressions[ a.index ];
				const auto& right = kernel_.expressions[ b.index ];
				if ( left.type != right.type )
				{
					return false;
				}
				const auto same = [ & ]( ir::expression_id x, ir::expression_id y )
				{ return same_value( x, y, depth + 1 ); };
				if ( const auto* read
				    = std::get_if<ir::variable_read>( &left.operation ) )
				{
					const auto* other
					    = std::get_if<ir::variable_read>( &right.operation );
					return other && read->variable == other->variable;
				}
				if ( const auto* literal
				    = std::get_if<ir::constant>( &left.operation ) )
				{
					const auto* other
					    = std::get_if<ir::constant>( &right.operation );
					return other && literal->value == other->value;
				}
				if ( const auto* parameter
				    = std::get_if<ir::parameter_read>( &left.operation ) )
				{
					const auto* other
					    = std::get_if<ir::parameter_read>( &right.operation );
					return other && parameter->parameter == other->parameter;
				}
				if ( const auto* builtin
				    = std::get_if<ir::builtin_read>( &left.operation ) )
				{
					const auto* other
					    = std::get_if<ir::builtin_read>( &right.operation );
					return other && launch_value( builtin->kind )
					    && builtin->kind == other->kind
					    && builtin->component == other->component
					    && builtin->index == other->index;
				}
				if ( const auto* convert
				    = std::get_if<ir::integer_to_float>( &left.operation ) )
				{
					const auto* other
					    = std::get_if<ir::integer_to_float>( &right.operation );
					return other && convert->rounding == other->rounding
					    && convert->signed_source == other->signed_source
					    && convert->result_format == other->result_format
					    && same( convert->value, other->value );
				}
				if ( const auto* extend
				    = std::get_if<ir::zero_extend>( &left.operation ) )
				{
					const auto* other
					    = std::get_if<ir::zero_extend>( &right.operation );
					return other && same( extend->value, other->value );
				}
				if ( const auto* extend
				    = std::get_if<ir::sign_extend>( &left.operation ) )
				{
					const auto* other
					    = std::get_if<ir::sign_extend>( &right.operation );
					return other && same( extend->value, other->value );
				}
				if ( const auto* truncate
				    = std::get_if<ir::truncate>( &left.operation ) )
				{
					const auto* other
					    = std::get_if<ir::truncate>( &right.operation );
					return other && same( truncate->value, other->value );
				}
				return false;
			}

			// The test must depend on the counter, not a converted invariant.
			bool projection( ir::expression_id id, ir::variable_id counter,
			    unsigned depth = 0 ) const
			{
				if ( depth == 16 )
				{
					return false;
				}
				id = resolved( id );
				const auto& value = kernel_.expressions[ id.index ];
				const auto next = [ & ]( ir::expression_id child )
				{ return projection( child, counter, depth + 1 ); };
				if ( const auto* read
				    = std::get_if<ir::variable_read>( &value.operation ) )
				{
					return read->variable == counter;
				}
				if ( const auto* convert
				    = std::get_if<ir::integer_to_float>( &value.operation ) )
				{
					return next( convert->value );
				}
				if ( const auto* extend
				    = std::get_if<ir::zero_extend>( &value.operation ) )
				{
					return next( extend->value );
				}
				if ( const auto* extend
				    = std::get_if<ir::sign_extend>( &value.operation ) )
				{
					return next( extend->value );
				}
				if ( const auto* truncate
				    = std::get_if<ir::truncate>( &value.operation ) )
				{
					return next( truncate->value );
				}
				return false;
			}

			// Delaying a memory or clock read could change its value.
			bool pure_value( ir::expression_id id, unsigned depth = 0 ) const
			{
				if ( depth == 16 )
				{
					return false;
				}
				const auto& value = kernel_.expressions[ id.index ];
				const auto& op = value.operation;
				if ( const auto* read = std::get_if<ir::variable_read>( &op ) )
				{
					if ( const auto folded = folded_read( id, read->variable ) )
					{
						return pure_value( *folded, depth + 1 );
					}
					return true;
				}
				if ( const auto* builtin = std::get_if<ir::builtin_read>( &op ) )
				{
					return launch_value( builtin->kind );
				}
				if ( std::holds_alternative<ir::load>( op )
				    || std::holds_alternative<ir::cluster_ordered_load>( op )
				    || std::holds_alternative<ir::mbarrier_test_wait>( op )
				    || std::holds_alternative<ir::mbarrier_pending_count>( op )
				    || std::holds_alternative<ir::resource_query>( op )
				    || std::holds_alternative<ir::tensormap_query>( op ) )
				{
					return false;
				}
				std::vector<ir::expression_id> operands;
				if ( !children( value, operands ) )
				{
					return false;
				}
				return std::ranges::all_of( operands,
				    [ & ]( ir::expression_id child )
				    { return pure_value( child, depth + 1 ); } );
			}

			template <typename Predicate>
			bool any_variable(
			    ir::expression_id id, Predicate predicate, unsigned depth = 0 ) const
			{
				if ( depth == 16 )
				{
					return false;
				}
				const auto& value = kernel_.expressions[ id.index ];
				if ( const auto* read
				    = std::get_if<ir::variable_read>( &value.operation ) )
				{
					if ( const auto folded = folded_read( id, read->variable ) )
					{
						return any_variable(
						    *folded, predicate, depth + 1 );
					}
					return predicate( read->variable.index );
				}
				std::vector<ir::expression_id> operands;
				static_cast<void>( children( value, operands ) );
				return std::ranges::any_of( operands,
				    [ & ]( ir::expression_id child )
				    { return any_variable( child, predicate, depth + 1 ); } );
			}

			// Delaying `init` must preserve both its inputs and the counter
			// value seen by intervening assignments.
			bool movable_initial( const ir::assign& init, ir::variable_id counter,
			    std::span<const node> between ) const
			{
				const auto reads_counter = [ & ]( ir::expression_id id )
				{
					return any_variable( id, [ & ]( std::uint32_t variable )
					    { return variable == counter.index; } );
				};
				if ( !pure_value( init.value ) || reads_counter( init.value ) )
				{
					return false;
				}
				for ( const auto& item : between )
				{
					const auto* assign = assignment( item );
					if ( !assign || assign->destination == counter
					    || !pure_value( assign->value )
					    || reads_counter( assign->value ) )
					{
						return false;
					}
					const auto written = assign->destination.index;
					if ( any_variable( init.value,
					         [ & ]( std::uint32_t variable )
					         { return variable == written; } ) )
					{
						return false;
					}
				}
				return true;
			}

			// The entry and latch must agree on the converted counter test,
			// including NaN handling, rounding and flush mode.
			bool float_countable( const node& before, std::span<const node> body,
			    condition test, condition entry ) const
			{
				if ( body.empty() )
				{
					return false;
				}
				const auto* initial = assignment( before );
				const auto* step = assignment( body.back() );
				if ( !initial || !step || initial->destination != step->destination
				    || !increments( *step, step->destination )
				    || continues( body ) != 0 )
				{
					return false;
				}
				const auto latch = float_comparison( test );
				const auto guard = float_comparison( entry );
				if ( !latch || !guard )
				{
					return false;
				}
				const auto counter = step->destination;
				if ( projection( latch->left, counter )
				    == projection( latch->right, counter ) )
				{
					return false;
				}
				return guard->relation == latch->relation
				    && guard->flush_subnormals == latch->flush_subnormals
				    && same_value( guard->left, latch->left )
				    && same_value( guard->right, latch->right );
			}

			bool count_loop( const node& before, node& loop )
			{
				if ( ( loop.loop != loop_kind::pre_test
				         && loop.loop != loop_kind::post_test )
				    || !countable(
				        before, loop.first, loop.test, std::nullopt, false ) )
				{
					return false;
				}
				if ( loop.loop == loop_kind::post_test )
				{
					// Only an extra, side-effect-free first test is allowed.
					// Never infer a trip from the direction of the update.
					const auto& init = *assignment( before );
					const auto latch = *comparison( loop.test );
					const auto start
					    = *stable_operand( init.value, init.destination );
					if ( !std::holds_alternative<ir::constant>(
					         kernel_.expressions[ start.index ].operation )
					    || !speculative( latch.left, {} )
					    || !speculative( latch.right, {} )
					    || !proves( latch, init, {}, true ) )
					{
						return false;
					}
				}
				make_counted( before, loop );
				return true;
			}

			bool can_hoist( const node& choice, std::span<const node> pre,
			    const ir::assign& init ) const
			{
				const auto& loop = choice.first.back();
				const auto local = [ & ]( ir::variable_id variable )
				{
					return local_counter(
					    variable, none, loop.test, choice.first );
				};
				if ( !local( init.destination ) )
				{
					return false;
				}
				const auto assignments
				    = std::span<const node>( choice.first ).first( pre.size() + 1 );
				for ( std::size_t i = 0; i < pre.size(); ++i )
				{
					const auto& current = *assignment( pre[ i ] );
					if ( !speculative( current.value, assignments.subspan( i ) )
					    || !local( current.destination ) )
					{
						return false;
					}
				}
				return true;
			}

			void ranged_loop( std::vector<node>& nodes, std::size_t& index )
			{
				auto& choice = nodes[ index ];
				auto& arm = choice.first;
				auto& loop = arm.back();
				const auto& before = arm[ arm.size() - 2 ];
				if ( !countable(
				         before, loop.first, loop.test, std::nullopt, false ) )
				{
					return;
				}
				const auto& init = *assignment( before );
				const auto pre
				    = std::span<const node>( arm ).first( arm.size() - 2 );
				for ( const auto& item : pre )
				{
					const auto* assign = assignment( item );
					if ( !assign || assign->destination == init.destination )
					{
						return;
					}
				}
				const auto latch = *comparison( loop.test );
				const auto* left = std::get_if<ir::variable_read>(
				    &kernel_.expressions[ latch.left.index ].operation );
				const bool counter_left = left && left->variable == init.destination
				    && !plan_.at_read[ latch.left.index ];
				// Setup can include non-speculatable address calculations.
				// Keep it and its guard in place; only absorb the adjacent init.
				if ( matches_initial(
				         choice.test, latch, counter_left, init, pre ) )
				{
					make_counted( before, loop );
					arm.erase( arm.end() - 2 );
					return;
				}
				// The new header evaluates the latch once more, before the body.
				if ( !speculative( latch.left, {} )
				    || !speculative( latch.right, {} ) )
				{
					return;
				}
				auto guard = comparison( choice.test );
				const auto taken = guard ? guard_facts( *guard, pre )
				                         : facts{ pre, std::nullopt, {} };
				if ( !proves( latch, init, taken, true ) )
				{
					return;
				}
				bool hoist = false;
				if ( guard && taken.variable )
				{
					guard->relation = inverse( guard->relation );
					hoist = proves(
					            latch, init, guard_facts( *guard, pre ), false )
					    && can_hoist( choice, pre, init );
				}
				make_counted( before, loop );
				arm.erase( arm.end() - 2 );
				if ( hoist )
				{
					auto sequence = std::move( arm );
					choice = std::move( sequence.front() );
					nodes.insert( nodes.begin()
					        + static_cast<std::ptrdiff_t>( index ) + 1,
					    std::make_move_iterator( sequence.begin() + 1 ),
					    std::make_move_iterator( sequence.end() ) );
					index += sequence.size() - 1;
				}
			}

			void rotated_loop( std::vector<node>& nodes, std::size_t& index )
			{
				auto& choice = nodes[ index ];
				auto& arm = choice.first;
				auto& loop = arm.back();
				if ( loop.loop != loop_kind::post_test
				    || ( arm.size() == 1 && index == 0 ) )
				{
					return;
				}
				const bool inside = arm.size() > 1;
				const auto& before
				    = inside ? arm[ arm.size() - 2 ] : nodes[ index - 1 ];
				if ( arm.size() > 2
				    || !countable(
				        before, loop.first, loop.test, choice.test, false ) )
				{
					if ( inside )
					{
						ranged_loop( nodes, index );
					}
					return;
				}
				const auto& init = *assignment( before );
				const auto* previous
				    = index == 0 ? nullptr : assignment( nodes[ index - 1 ] );
				const bool duplicate = inside && previous
				    && previous->destination == init.destination
				    && same_operand( previous->value, init.value );
				if ( inside && !duplicate
				    && !local_counter( init.destination, before.statement,
				        loop.test, loop.first ) )
				{
					return;
				}
				make_counted( before, loop );
				auto result = std::move( loop );
				choice = std::move( result );
				if ( !inside || duplicate )
				{
					--index;
					nodes.erase(
					    nodes.begin() + static_cast<std::ptrdiff_t>( index ) );
				}
			}

			bool returns( const node& item ) const
			{
				return item.kind == node_kind::exit
				    || ( item.kind == node_kind::statement
				        && !statements_[ item.statement ].guard
				        && std::holds_alternative<ir::return_statement>(
				            statements_[ item.statement ].operation ) );
			}

			bool other_exit( std::span<const node> body ) const
			{
				for ( const auto& item : body )
				{
					if ( item.kind == node_kind::break_loop
					    || item.kind == node_kind::exit
					    || ( item.kind == node_kind::statement
					        && std::holds_alternative<ir::return_statement>(
					            statements_[ item.statement ].operation ) )
					    || ( item.kind == node_kind::conditional
					        && ( other_exit( item.first )
					            || other_exit( item.second ) ) ) )
					{
						return true;
					}
				}
				return false;
			}

			// A shared bare return can appear at both entry and latch.
			bool count_return_loop( std::vector<node>& nodes, std::size_t index ) const
			{
				auto& loop = nodes[ index ];
				auto& body = loop.first;
				if ( index < 2 || loop.loop != loop_kind::infinite
				    || body.size() < 2 )
				{
					return false;
				}
				const bool inside = nodes[ index - 1 ].kind == node_kind::statement;
				const auto& guard = nodes[ inside ? index - 2 : index - 1 ];
				const auto& init = nodes[ inside ? index - 1 : index - 2 ];
				if ( guard.kind != node_kind::conditional || !guard.second.empty()
				    || guard.first.size() != 1 || !returns( guard.first.front() ) )
				{
					return false;
				}
				const bool split = returns( body.back() );
				const auto end = body.size() - ( split ? 2 : 1 );
				auto& choice = body[ end ];
				if ( choice.kind != node_kind::conditional || !choice.second.empty()
				    || choice.first.size() != 1
				    || ( split
				            ? choice.first.front().kind != node_kind::continue_loop
				            : !returns( choice.first.front() ) ) )
				{
					return false;
				}
				auto& exit = split ? body.back() : choice.first.front();
				const auto& early = guard.first.front();
				if ( early.kind != exit.kind )
				{
					return false;
				}
				// Distinct returns may have absorbed different result expressions.
				if ( exit.kind == node_kind::statement
				    && early.statement != exit.statement )
				{
					for ( const auto result : kernel_.results )
					{
						if ( replacement( early.statement, result.index )
						    != replacement( exit.statement, result.index ) )
						{
							return false;
						}
					}
				}
				const condition entry{ guard.test.statement, !guard.test.negated };
				const condition latch{ choice.test.statement,
				    split ? choice.test.negated : !choice.test.negated };
				const auto prefix = std::span<const node>( body ).first( end );
				if ( !countable( init, prefix, latch, entry, inside )
				    || other_exit( prefix ) )
				{
					return false;
				}
				auto tail = std::move( exit );
				body.resize( end );
				loop.test = latch;
				make_counted( init, loop );
				nodes[ index - 2 ] = std::move( loop );
				nodes[ index - 1 ] = std::move( tail );
				nodes.erase( nodes.begin() + static_cast<std::ptrdiff_t>( index ) );
				return true;
			}

			// Keep the floating test: rounding the counter can change which
			// iterations pass compared with an integer test.
			bool count_float_return_loop( std::vector<node>& nodes, std::size_t index )
			{
				if ( index < 2 )
				{
					return false;
				}
				const auto& guard = nodes[ index - 1 ];
				if ( guard.kind != node_kind::conditional || !guard.second.empty()
				    || guard.first.size() != 1 || !returns( guard.first.front() ) )
				{
					return false;
				}
				auto& loop = nodes[ index ];
				auto& body = loop.first;
				const auto shape = loop.loop;
				if ( ( shape != loop_kind::infinite
				         && shape != loop_kind::post_test )
				    || body.size() < 2 )
				{
					return false;
				}
				std::optional<condition> latch;
				std::optional<node> tail;
				bool split = false;
				std::size_t prefix = body.size();
				if ( shape == loop_kind::post_test )
				{
					latch = loop.test;
				}
				else
				{
					split = returns( body.back() );
					const auto& last
					    = body[ split ? body.size() - 2 : body.size() - 1 ];
					if ( last.kind != node_kind::conditional
					    || !last.second.empty() || last.first.size() != 1
					    || last.first.front().kind != node_kind::continue_loop )
					{
						return false;
					}
					latch = last.test;
					if ( split )
					{
						// Copied: a rejected candidate must leave the tree as it was.
						tail = body.back();
					}
					prefix = body.size() - ( split ? 2 : 1 );
				}
				if ( prefix < 2 )
				{
					return false;
				}
				const auto* step = assignment( body[ prefix - 1 ] );
				if ( !step )
				{
					return false;
				}
				const auto counter = step->destination;
				std::size_t start = none;
				for ( auto at = index - 1; at-- > 0; )
				{
					const auto* assign = assignment( nodes[ at ] );
					if ( !assign )
					{
						return false;
					}
					if ( assign->destination == counter )
					{
						start = at;
						break;
					}
				}
				if ( start == none
				    || !movable_initial( *assignment( nodes[ start ] ), counter,
				        std::span<const node>( nodes ).subspan(
				            start + 1, index - start - 2 ) ) )
				{
					return false;
				}
				const auto prefix_nodes
				    = std::span<const node>( body ).first( prefix );
				const condition entry{ guard.test.statement, !guard.test.negated };
				if ( !float_countable( nodes[ start ], prefix_nodes, *latch, entry )
				    || other_exit( prefix_nodes ) )
				{
					return false;
				}
				// The zero-trip path must return the same folded results as the guard.
				const auto* exit = tail ? &*tail
				    : index + 1 < nodes.size() && returns( nodes[ index + 1 ] )
				    ? &nodes[ index + 1 ]
				    : nullptr;
				if ( !exit || exit->kind != guard.first.front().kind )
				{
					return false;
				}
				const auto& early = guard.first.front();
				if ( exit->kind == node_kind::statement
				    && exit->statement != early.statement )
				{
					for ( const auto result : kernel_.results )
					{
						if ( replacement( exit->statement, result.index )
						    != replacement(
						        early.statement, result.index ) )
						{
							return false;
						}
					}
				}
				auto counted = std::move( loop );
				auto& inner = counted.first;
				if ( shape == loop_kind::infinite )
				{
					if ( split )
					{
						inner.pop_back();
					}
					inner.pop_back();
				}
				counted.step = inner.back().statement;
				inner.pop_back();
				counted.loop = loop_kind::counted;
				counted.statement = nodes[ start ].statement;
				counted.test = *latch;
				nodes.erase(
				    nodes.begin() + static_cast<std::ptrdiff_t>( index - 1 ) );
				nodes.erase( nodes.begin() + static_cast<std::ptrdiff_t>( start ) );
				const auto position = index - 2;
				nodes[ position ] = std::move( counted );
				if ( tail )
				{
					nodes.insert( nodes.begin()
					        + static_cast<std::ptrdiff_t>( position + 1 ),
					    std::move( *tail ) );
				}
				return true;
			}

			// With no jump targets, a terminal arm can follow the loop if no
			// other break can reach it and no other continue can test the latch.
			void extract_latch_tail( std::vector<node>& nodes, std::size_t index ) const
			{
				auto& loop = nodes[ index ];
				auto& body = loop.first;
				if ( loop.loop != loop_kind::infinite || body.size() < 2 )
				{
					return;
				}
				const bool split = body.back().kind != node_kind::conditional;
				auto latch = body.end() - 1;
				if ( split )
				{
					latch = std::ranges::find_if( body,
					    []( const node& item )
					    {
						    return item.kind == node_kind::conditional
						        && only(
						            item.first, node_kind::continue_loop );
					    } );
					if ( latch == body.end() )
					{
						return;
					}
				}
				if ( !latch->second.empty() || latch->first.empty() )
				{
					return;
				}
				const auto& last = split ? body.back() : latch->first.back();
				const bool stop = last.kind == node_kind::break_loop;
				if ( ( !stop && !returns( last ) )
				    || continues( body ) != ( split ? 1u : 0u )
				    || transfers( body, node_kind::break_loop )
				        != ( stop ? 1u : 0u ) )
				{
					return;
				}
				loop.loop = loop_kind::post_test;
				loop.test = latch->test;
				if ( !split )
				{
					loop.test.negated = !loop.test.negated;
				}

				// Keep both ranges alive across a possible reallocation of nodes.
				const auto prefix = latch - body.begin();
				auto sequence = std::move( body );
				auto& tail = split ? sequence : sequence.back().first;
				if ( stop )
				{
					tail.pop_back();
				}
				const auto begin = split ? tail.begin() + prefix + 1 : tail.begin();
				nodes.insert(
				    nodes.begin() + static_cast<std::ptrdiff_t>( index ) + 1,
				    std::make_move_iterator( begin ),
				    std::make_move_iterator( tail.end() ) );
				sequence.resize( static_cast<std::size_t>( prefix ) );
				nodes[ index ].first = std::move( sequence );
			}

			void simplify( std::vector<node>& nodes,
			    std::span<const ir::label_id> targets, bool tails )
			{
				std::erase_if( nodes,
				    [ & ]( const node& item )
				    {
					    return item.kind == node_kind::label
					        && !std::ranges::contains( targets, item.label );
				    } );
				for ( std::size_t index = 0; index < nodes.size(); ++index )
				{
					auto& item = nodes[ index ];
					simplify( item.first, targets, tails );
					simplify( item.second, targets, tails );
					if ( item.kind == node_kind::loop )
					{
						shape_loop( item );
						if ( targets.empty() )
						{
							if ( count_return_loop( nodes, index ) )
							{
								--index;
								continue;
							}
							if ( tails )
							{
								extract_latch_tail( nodes, index );
								extract_tail( nodes, index );
							}
							if ( count_float_return_loop(
							         nodes, index ) )
							{
								--index;
								continue;
							}
						}
					}
					else if ( item.kind == node_kind::conditional )
					{
						if ( item.first.empty() && item.second.empty() )
						{
							nodes.erase( nodes.begin()
							    + static_cast<std::ptrdiff_t>(
							        index ) );
							--index;
							continue;
						}
						if ( item.first.empty()
						    || ( jumps_away( item.second )
						        && !jumps_away( item.first ) ) )
						{
							negate( item );
						}
						if ( !item.second.empty()
						    && jumps_away( item.first ) )
						{
							auto rest = std::move( item.second );
							item.second.clear();
							nodes.insert( nodes.begin()
							        + static_cast<std::ptrdiff_t>(
							            index )
							        + 1,
							    std::make_move_iterator( rest.begin() ),
							    std::make_move_iterator( rest.end() ) );
							continue;
						}
						if ( targets.empty() && item.second.empty()
						    && only( item.first, node_kind::loop )
						    && item.first.front().loop
						        == loop_kind::post_test
						    && same_test(
						        item.test, item.first.front().test ) )
						{
							auto loop = std::move( item.first.front() );
							loop.loop = loop_kind::pre_test;
							item = std::move( loop );
						}
						else if ( targets.empty() && item.second.empty()
						    && !item.first.empty()
						    && item.first.back().kind == node_kind::loop )
						{
							rotated_loop( nodes, index );
							continue;
						}
					}
					if ( nodes[ index ].kind == node_kind::loop
					    && targets.empty() && index != 0
					    && count_loop( nodes[ index - 1 ], nodes[ index ] ) )
					{
						--index;
						nodes.erase( nodes.begin()
						    + static_cast<std::ptrdiff_t>( index ) );
					}
				}
			}

			const ir::kernel& kernel_;
			const std::vector<ir::statement>& statements_;
			const fold_plan& plan_;
			std::span<const statement_effects> effects_;
			const std::vector<bool>& removed_;
			std::uint32_t label_count_{};
			std::vector<std::size_t> definitions_;
			std::vector<block> blocks_;
			std::vector<std::size_t> order_;
			std::vector<std::size_t> rpo_;
			std::vector<std::size_t> idom_;
			std::vector<bool> header_;
			std::vector<bool> merge_;
			std::vector<std::vector<std::size_t>> merges_;
			std::vector<loop_frame> loops_;
			bool irreducible_{};
		};
	}

	structured_body structure( const ir::kernel& kernel, const fold_plan& plan )
	{
		return builder( kernel, plan ).run();
	}
}
