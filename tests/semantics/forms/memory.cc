#include "families.hh"
#include "memory_matrix.hh"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <ostream>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

namespace kerneldec::semantics
{
	namespace
	{
		struct access
		{
			std::string_view before_space;
			std::string_view after_space;
		};

		constexpr access plain{ "", "" };
		constexpr access non_coherent{ "", ".nc" };
		constexpr std::array<access, 13> scalar_load_accesses{
		    { { ".weak", "" }, { "", ".ca" }, { "", ".cg" }, { "", ".cs" }, { "", ".lu" },
		        { "", ".cv" }, { ".volatile", "" }, { ".relaxed.cta", "" },
		        { ".relaxed.gpu", "" }, { ".relaxed.sys", "" }, { ".acquire.cta", "" },
		        { ".acquire.gpu", "" }, { ".acquire.sys", "" } } };
		constexpr std::array<access, 8> vector_load_accesses{
		    { plain, { ".weak", "" }, { "", ".ca" }, { "", ".cg" }, { "", ".cs" },
		        { "", ".lu" }, { "", ".cv" }, non_coherent } };
		constexpr std::array<access, 12> scalar_store_accesses{ { { ".weak", "" },
		    { "", ".wb" }, { "", ".cg" }, { "", ".cs" }, { "", ".wt" }, { ".volatile", "" },
		    { ".relaxed.cta", "" }, { ".relaxed.gpu", "" }, { ".relaxed.sys", "" },
		    { ".release.cta", "" }, { ".release.gpu", "" }, { ".release.sys", "" } } };
		constexpr std::array<access, 6> vector_store_accesses{ { plain, { ".weak", "" },
		    { "", ".wb" }, { "", ".cg" }, { "", ".cs" }, { "", ".wt" } } };

		// Accesses PTX ISA 9.7.10.8/9.7.10.11 allow outside .global: .weak everywhere,
		// .volatile except .const, ordered accesses on .shared and generic addresses.
		constexpr access weak{ ".weak", "" };
		constexpr std::array<access, 8> window_load_accesses{ { weak, { ".volatile", "" },
		    { ".relaxed.cta", "" }, { ".relaxed.gpu", "" }, { ".relaxed.sys", "" },
		    { ".acquire.cta", "" }, { ".acquire.gpu", "" }, { ".acquire.sys", "" } } };
		constexpr std::array<access, 8> window_store_accesses{ { weak, { ".volatile", "" },
		    { ".relaxed.cta", "" }, { ".relaxed.gpu", "" }, { ".relaxed.sys", "" },
		    { ".release.cta", "" }, { ".release.gpu", "" }, { ".release.sys", "" } } };

		constexpr std::uint64_t vector_offset = 16;

		std::string spelling( std::string_view base, std::string_view space,
		    const access& qualifiers, std::string_view vector, const scalar& type )
		{
			return std::string( base ) + std::string( qualifiers.before_space )
			    + ( space.empty() ? std::string() : "." + std::string( space ) )
			    + std::string( qualifiers.after_space ) + std::string( vector ) + "."
			    + type.name;
		}

		std::vector<scalar> memory_types()
		{
			std::vector<scalar> result;
			for ( const char kind : { 'b', 'u', 's' } )
			{
				for ( const unsigned bits : { 8u, 16u, 32u, 64u } )
				{
					result.push_back( make_scalar( kind, bits ) );
				}
			}
			result.push_back( make_scalar( 'f', 32 ) );
			result.push_back( make_scalar( 'f', 64 ) );
			return result;
		}

		std::string address( std::string_view base, int offset )
		{
			std::string result = "[" + std::string( base );
			if ( offset != 0 )
			{
				result += "+" + std::to_string( offset );
			}
			return result + "]";
		}

		std::uint64_t load( const form& item, const input& values, std::size_t )
		{
			return extend( values.a, item.type.bits, item.type.is_signed );
		}

		std::uint64_t store( const form& item, const input& values, std::size_t )
		{
			const auto stored_bits = mask( item.type.bits );
			return ( output_sentinel & ~stored_bits ) | ( values.a & stored_bits );
		}

		void write_memory_base( std::ostream& out, std::string_view base, int offset )
		{
			out << "\tadd.u64 %memory, " << base << ", " << -offset << ";\n";
		}

		constexpr std::string_view create_policy
		    = "\tcreatepolicy.fractional.L2::evict_last.b64 %policy, 0f3F000000;\n";

		std::string policy_operand( bool cache_hint )
		{
			return cache_hint ? ", %policy" : "";
		}

		void write_policy( std::ostream& out, bool cache_hint )
		{
			if ( cache_hint )
			{
				out << create_policy;
			}
		}

		std::uint64_t mixed( std::uint64_t value );

		// One quad owns a 256-bit store. Repeat each pass over the opcodes with the
		// opposite guard so every owner and every reported load word sees both cases.
		std::vector<input> batch_inputs( unsigned variants )
		{
			constexpr unsigned passes = 6;
			std::vector<input> result;
			result.reserve( passes * variants * 4 );
			for ( unsigned pass = 0; pass < passes; ++pass )
			{
				for ( unsigned lane = 0; lane < variants * 4; ++lane )
				{
					const auto seed = ( pass / 2 * variants * 4 + lane ) * 4;
					result.push_back( { mixed( seed ), mixed( seed + 1 ),
					    mixed( seed + 2 ), pass % 2 ? mixed( seed + 3 ) : 0 } );
				}
			}
			return result;
		}

		void write_memory_dispatch( std::ostream& out, const form& item, unsigned variants )
		{
			if ( variants <= 1 )
			{
				write_dispatch( out, item.instruction );
				return;
			}
			// Each spelling must execute under its own PTX guard.
			constexpr std::array<std::string_view, 3> guards{
			    "", "@%guard ", "@!%guard " };
			out << "\tshr.u32 %temp, %index, 2;\n\trem.u32 %temp, %temp, " << variants
			    << ";\n\tmad.lo.u32 %temp, %temp, 3, %mode;\n"
			       "targets: .branchtargets ";
			for ( unsigned slot = 0; slot < variants * guards.size(); ++slot )
			{
				out << ( slot == 0 ? "" : ", " ) << "access_" << slot;
			}
			out << ";\n\tbrx.idx %temp, targets;\n";
			std::string_view remaining = item.instruction;
			unsigned slot = 0;
			while ( !remaining.empty() )
			{
				const auto statement
				    = remaining.substr( 0, remaining.find( ';' ) + 1 );
				for ( const auto guard : guards )
				{
					out << "access_" << slot++ << ":\n\t" << guard << statement
					    << "\n\tbra done;\n";
				}
				remaining.remove_prefix( statement.size() );
			}
		}

		form& scalar_load( std::vector<form>& result, std::string name, const scalar& type,
		    int offset, bool cache_hint = false, unsigned variants = 0 )
		{
			auto& item = result.emplace_back( make_form( std::move( name ), type,
			    "%d, " + address( "%memory", offset ) + policy_operand( cache_hint ),
			    64 ) );
			item.declarations = cache_hint ? "\t.reg .b64 %policy;\n" : "";
			item.boundaries = variants ? batch_inputs( variants )
			                           : standard_boundaries( type.bits );
			item.body = [ offset, cache_hint, variants ](
			                const form& loaded, std::ostream& out )
			{
				write_policy( out, cache_hint );
				write_memory_base( out, "%in", offset );
				write_memory_dispatch( out, loaded, variants );
				write_result( out, loaded );
			};
			item.reference = lane_reference( load );
			return item;
		}

		void scalar_store( std::vector<form>& result, std::string name, const scalar& type,
		    int offset, bool cache_hint = false, unsigned variants = 0 )
		{
			auto& item = result.emplace_back( make_form( std::move( name ), type,
			    address( "%memory", offset ) + ", %raw_a"
			        + policy_operand( cache_hint ),
			    64 ) );
			item.declarations = cache_hint ? "\t.reg .b64 %policy;\n" : "";
			item.boundaries = variants ? batch_inputs( variants )
			                           : standard_boundaries( type.bits );
			if ( type.bits < 64 )
			{
				item.preserved_output_bits = ~std::uint64_t{} << type.bits;
			}
			item.body = [ offset, cache_hint, variants ](
			                const form& stored, std::ostream& out )
			{
				write_policy( out, cache_hint );
				write_memory_base( out, "%out", offset );
				write_memory_dispatch( out, stored, variants );
				out << "done:\n";
				write_value( out, stored );
			};
			item.reference = lane_reference( store );
		}

		// ldu needs a warp-uniform address (PTX ISA 9.7.10.10): every thread of the 32-thread
		// block reads the input of its first thread.
		void uniform_load( std::vector<form>& result, std::string name, const scalar& type )
		{
			auto& item = result.emplace_back(
			    make_form( std::move( name ), type, "%d, [%memory+8]", 64 ) );
			item.boundaries = standard_boundaries( type.bits );
			item.body = []( const form& loaded, std::ostream& out )
			{
				out << "\tand.b32 %temp, %index, 31;\n\tmul.wide.u32 %offset, "
				       "%temp, 32;\n"
				       "\tsub.u64 %memory, %in, %offset;\n\tadd.u64 %memory, "
				       "%memory, -8;\n";
				write_standard_body( loaded, out );
			};
			item.reference
			    = []( const form& loaded, std::span<const input> launch_inputs,
			          std::size_t thread, unsigned guard_mode ) -> std::uint64_t
			{
				if ( !is_active( launch_inputs[ thread ], guard_mode ) )
				{
					return output_sentinel;
				}
				return extend( launch_inputs[ thread & ~std::size_t{ 31 } ].a,
				    loaded.type.bits, loaded.type.is_signed );
			};
		}

		// Element registers are wider than integer elements where the 128-bit register
		// budget allows, so loads also check extension and stores truncation.
		struct vector_layout
		{
			unsigned count{};
			unsigned element_bits{};
			unsigned register_bits{};
			bool is_signed{};

			[[nodiscard]] bool split() const
			{
				return count * register_bits > 64;
			}
		};

		vector_layout layout_of( const scalar& type, unsigned count )
		{
			const bool floating = type.name.front() == 'f';
			const unsigned register_bits = floating
			    ? type.bits
			    : std::min( { std::max( 16u, 2 * type.bits ), 128 / count, 64u } );
			return { count, type.bits, register_bits, type.is_signed };
		}

		std::uint64_t initial_register( const vector_layout& layout, unsigned index )
		{
			return ( output_sentinel >> ( index * layout.register_bits % 64 ) )
			    & mask( layout.register_bits );
		}

		std::uint64_t bits_at(
		    std::uint64_t low, std::uint64_t high, unsigned position, unsigned bits )
		{
			return ( ( position < 64 ? low : high ) >> ( position % 64 ) )
			    & mask( bits );
		}

		// Registers are packed at register-width strides; a split layout reports the
		// upper 64 bits on odd threads.
		std::uint64_t combine( const vector_layout& layout,
		    const std::array<std::uint64_t, 4>& registers, bool upper )
		{
			const unsigned per_word = layout.split() ? layout.count / 2 : layout.count;
			const unsigned first = upper ? per_word : 0;
			std::uint64_t value = 0;
			for ( unsigned index = 0; index < per_word; ++index )
			{
				value |= registers[ first + index ]
				    << ( index * layout.register_bits );
			}
			return value;
		}

		std::vector<input> element_boundaries( unsigned bits )
		{
			if ( bits == 64 )
			{
				return standard_boundaries( 64 );
			}
			const auto values = boundary_values( bits, bits );
			std::vector<input> result;
			for ( std::size_t first = 0; first < values.size(); ++first )
			{
				std::uint64_t a = 0;
				std::uint64_t b = 0;
				for ( unsigned index = 0; index < 64 / bits; ++index )
				{
					a |= ( values[ ( first + index ) % values.size() ]
					         & mask( bits ) )
					    << ( index * bits );
					b |= ( values[ ( first + index + 5 ) % values.size() ]
					         & mask( bits ) )
					    << ( index * bits );
				}
				result.push_back( { a, b, 0, 0 } );
				result.push_back( { a, b, 0, 1 } );
			}
			return result;
		}

		std::string declarations( const vector_layout& layout )
		{
			return "\t.reg .b" + std::to_string( layout.register_bits )
			    + " %e<4>;\n\t.reg .b64 %part;\n\t.reg .pred %odd;\n";
		}

		std::string registers( unsigned count, std::span<const unsigned> targets = {} )
		{
			std::string result = "{";
			for ( unsigned index = 0; index < count; ++index )
			{
				result += index == 0 ? "%e" : ", %e";
				result
				    += std::to_string( targets.empty() ? index : targets[ index ] );
			}
			return result + "}";
		}

		void write_parity( std::ostream& out )
		{
			out << "\tand.b32 %temp, %index, 1;\n\tsetp.ne.u32 %odd, %temp, 0;\n";
		}

		void write_combine(
		    std::ostream& out, const vector_layout& layout, unsigned first, unsigned count )
		{
			out << "\tmov.b64 %value, 0;\n";
			for ( unsigned index = 0; index < count; ++index )
			{
				const auto bits = layout.register_bits;
				if ( bits == 64 )
				{
					out << "\tmov.b64 %part, %e" << first + index << ";\n";
				}
				else
				{
					out << "\tcvt.u64.u" << bits << " %part, %e"
					    << first + index << ";\n";
				}
				if ( index != 0 )
				{
					out << "\tshl.b64 %part, %part, " << index * bits << ";\n";
				}
				out << "\tor.b64 %value, %value, %part;\n";
			}
		}

		void write_vector_result( std::ostream& out, const vector_layout& layout )
		{
			out << "done:\n";
			if ( !layout.split() )
			{
				write_combine( out, layout, 0, layout.count );
			}
			else
			{
				out << "\t@%odd bra upper;\n";
				write_combine( out, layout, 0, layout.count / 2 );
				out << "\tbra combined;\nupper:\n";
				write_combine( out, layout, layout.count / 2, layout.count / 2 );
				out << "combined:\n";
			}
			out << "\tst.global.u64 [%out], %value;\n";
		}

		void write_initial_registers( std::ostream& out, const vector_layout& layout )
		{
			for ( unsigned index = 0; index < layout.count; ++index )
			{
				out << "\tmov.b" << layout.register_bits << " %e" << index << ", "
				    << initial_register( layout, index ) << ";\n";
			}
		}

		// Global vectors read (a, b) of the thread, or of the previous thread when an odd
		// thread reports the upper half; parameter vectors read the fixed payload.
		// A uniform (ldu) vector reads the input of the warp's first thread on every thread.
		void vector_load( std::vector<form>& result, std::string name, const scalar& type,
		    unsigned count, bool parameter, int offset,
		    std::array<unsigned, 4> targets = { 0, 1, 2, 3 }, bool uniform = false,
		    bool cache_hint = false, unsigned variants = 0 )
		{
			const auto layout = layout_of( type, count );
			const int displacement = variants ? 0 : static_cast<int>( vector_offset );
			const auto operands
			    = registers( count, std::span( targets ).first( count ) ) + ", "
			    + ( parameter ? address( "payload", offset )
			                  : address( "%memory", displacement ) )
			    + policy_operand( cache_hint );
			auto& item = result.emplace_back(
			    make_form( std::move( name ), type, operands, 64 ) );
			item.declarations = declarations( layout );
			item.boundaries
			    = variants ? batch_inputs( variants ) : element_boundaries( type.bits );
			if ( cache_hint )
			{
				item.declarations += "\t.reg .b64 %policy;\n";
			}
			item.body = [ layout, parameter, uniform, cache_hint, variants,
			                displacement ]( const form& loaded, std::ostream& out )
			{
				write_policy( out, cache_hint );
				write_parity( out );
				if ( uniform )
				{
					out << "\tand.b32 %temp, %index, 31;\n\tmul.wide.u32 "
					       "%offset, %temp, "
					       "32;\n\tsub.u64 %memory, %in, %offset;\n";
					write_memory_base(
					    out, "%memory", static_cast<int>( vector_offset ) );
				}
				else if ( !parameter )
				{
					out << "\tmov.u64 %memory, %in;\n";
					if ( layout.split() )
					{
						out << "\t@%odd add.u64 %memory, %in, -32;\n";
					}
					write_memory_base( out, "%memory", displacement );
				}
				write_initial_registers( out, layout );
				write_memory_dispatch( out, loaded, variants );
				write_vector_result( out, layout );
			};
			item.reference
			    = [ layout, parameter, offset, targets, uniform ]( const form&,
			          std::span<const input> launch_inputs, std::size_t thread,
			          unsigned guard_mode ) -> std::uint64_t
			{
				const bool upper = layout.split() && thread % 2 == 1;
				const auto& own = launch_inputs[ thread ];
				const auto& data = uniform
				    ? launch_inputs[ thread & ~std::size_t{ 31 } ]
				    : upper && !parameter ? launch_inputs[ thread - 1 ]
				                          : own;
				std::array<std::uint64_t, 4> values{};
				for ( unsigned index = 0; index < layout.count; ++index )
				{
					values[ index ] = initial_register( layout, index );
				}
				if ( is_active( own, guard_mode ) )
				{
					for ( unsigned index = 0; index < layout.count; ++index )
					{
						const auto position = index * layout.element_bits;
						const auto element = parameter
						    ? bits_at( parameter_value, parameter_high,
						          static_cast<unsigned>( offset ) * 8
						              + position,
						          layout.element_bits )
						    : bits_at( data.a, data.b, position,
						          layout.element_bits );
						values[ targets[ index ] ]
						    = extend( element, layout.element_bits,
						          layout.is_signed )
						    & mask( layout.register_bits );
					}
				}
				return combine( layout, values, upper );
			};
		}

		// Register i holds bits [i * width, (i + 1) * width) of (a, b); a 128-bit store
		// from an even thread also fills the next thread's output word.
		void vector_store( std::vector<form>& result, std::string name, const scalar& type,
		    unsigned count, bool cache_hint = false, std::string elements = {},
		    unsigned variants = 0 )
		{
			const auto layout = layout_of( type, count );
			const int displacement = variants ? 0 : static_cast<int>( vector_offset );
			const auto stored_bits = count * type.bits;
			if ( elements.empty() )
			{
				elements = registers( count );
			}
			auto& item = result.emplace_back( make_form( std::move( name ), type,
			    address( "%memory", displacement ) + ", " + elements
			        + policy_operand( cache_hint ),
			    64 ) );
			item.declarations = declarations( layout );
			if ( cache_hint )
			{
				item.declarations += "\t.reg .b64 %policy;\n";
			}
			item.boundaries
			    = variants ? batch_inputs( variants ) : element_boundaries( type.bits );
			if ( stored_bits < 64 )
			{
				item.preserved_output_bits = ~std::uint64_t{} << stored_bits;
			}
			item.body = [ layout, stored_bits, cache_hint, variants, displacement ](
			                const form& stored, std::ostream& out )
			{
				write_policy( out, cache_hint );
				if ( stored_bits > 64 )
				{
					write_parity( out );
					out << "\t@%odd bra done;\n";
				}
				write_memory_base( out, "%out", displacement );
				for ( unsigned index = 0; index < layout.count; ++index )
				{
					const auto position = index * layout.register_bits;
					const auto source = position < 64 ? "%raw_a" : "%raw_b";
					if ( layout.register_bits == 64 )
					{
						out << "\tmov.b64 %e" << index << ", " << source
						    << ";\n";
						continue;
					}
					out << "\tshr.b64 %part, " << source << ", "
					    << position % 64 << ";\n\tcvt.u" << layout.register_bits
					    << ".u64 %e" << index << ", %part;\n";
				}
				write_memory_dispatch( out, stored, variants );
				out << "done:\n";
			};
			item.reference
			    = [ layout, stored_bits ]( const form&,
			          std::span<const input> launch_inputs, std::size_t thread,
			          unsigned guard_mode ) -> std::uint64_t
			{
				const bool upper = stored_bits > 64 && thread % 2 == 1;
				const auto& values = launch_inputs[ upper ? thread - 1 : thread ];
				if ( !is_active( values, guard_mode ) )
				{
					return output_sentinel;
				}
				std::array<std::uint64_t, 2> memory{};
				for ( unsigned index = 0; index < layout.count; ++index )
				{
					const auto element = bits_at( values.a, values.b,
					    index * layout.register_bits, layout.element_bits );
					const auto position = index * layout.element_bits;
					memory[ position / 64 ] |= element << ( position % 64 );
				}
				if ( stored_bits < 64 )
				{
					return ( output_sentinel & ~mask( stored_bits ) )
					    | memory[ 0 ];
				}
				return memory[ upper ? 1 : 0 ];
			};
		}

		std::uint64_t address_round_trip( const form&, std::span<const input> launch_inputs,
		    std::size_t thread, unsigned guard_mode )
		{
			return is_active( launch_inputs[ thread ], guard_mode ) ? 1 : 0;
		}

		void write_address_setup( std::ostream& out, std::string_view conversion )
		{
			out << "\tmov.u64 %generic, %in;\n\tadd.u64 %d, %generic, 8;\n"
			    << conversion;
		}

		void write_address_check( std::ostream& out, std::string_view conversion )
		{
			out << "done:\n"
			    << conversion << "\tsetp.eq.u64 %condition, %d, %generic;\n"
			    << "\tselp.u64 %value, 1, 0, %condition;\n"
			    << "\tst.global.u64 [%out], %value;\n";
		}

		enum class window : std::uint8_t
		{
			shared,
			shared_cta,
			local,
			constant,
		};

		constexpr std::array<window, 4> windows{
		    window::shared, window::shared_cta, window::local, window::constant };

		std::string_view space_of( window kind )
		{
			switch ( kind )
			{
			case window::shared:
				return "shared";
			case window::shared_cta:
				return "shared::cta";
			case window::local:
				return "local";
			case window::constant:
				return "const";
			}
			std::unreachable();
		}

		std::string storage_of( window kind )
		{
			return kind == window::shared_cta ? "shared"
			                                  : std::string( space_of( kind ) );
		}

		bool permitted( window kind, const access& qualifiers )
		{
			if ( qualifiers.before_space == ".weak" )
			{
				return true;
			}
			if ( qualifiers.before_space == ".volatile" )
			{
				return kind != window::constant;
			}
			return kind == window::shared || kind == window::shared_cta;
		}

		std::uint64_t mixed( std::uint64_t value )
		{
			value += 0x9e3779b97f4a7c15ull;
			value = ( value ^ ( value >> 30 ) ) * 0xbf58476d1ce4e5b9ull;
			value = ( value ^ ( value >> 27 ) ) * 0x94d049bb133111ebull;
			return value ^ ( value >> 31 );
		}

		// Constant table entry `index` (a, b): width and sign boundaries, then mixed words.
		std::array<std::uint64_t, 2> constant_entry( std::size_t index )
		{
			constexpr std::array<std::uint64_t, 16> boundaries{ 0, 1, 0x7f, 0x80, 0xff,
			    0x7fff, 0x8000, 0xffff, 0x7fffffff, 0x80000000, 0xffffffff,
			    0x7fffffffffffffffull, 0x8000000000000000ull, ~std::uint64_t{},
			    0xaaaaaaaaaaaaaaaaull, 0x5555555555555555ull };
			return { index < boundaries.size() ? boundaries[ index ] : mixed( index ),
			    mixed( index + 64 ) };
		}

		constexpr std::size_t constant_entries = 32;
		constexpr std::size_t shared_slot = 32;

		// Each thread owns a 32-byte shared slot of its block or a 32-byte local array; the
		// constant table has 16-byte entries selected by the thread index modulo 32.
		struct window_form
		{
			window kind{};
			bool narrow{};
			std::string table;

			[[nodiscard]] std::string_view base() const
			{
				return narrow ? "%window" : "%memory";
			}

			[[nodiscard]] std::string name() const
			{
				return kind == window::constant ? table : "memory_window";
			}

			[[nodiscard]] std::string declarations() const
			{
				std::string result;
				if ( kind == window::local )
				{
					result = "\t.local .align 16 .b8 memory_window[32];\n";
				}
				else if ( kind != window::constant )
				{
					result = "\t.shared .align 16 .b8 memory_window["
					    + std::to_string( shared_slot * 32 ) + "];\n";
				}
				return narrow ? result + "\t.reg .b32 %window;\n" : result;
			}

			[[nodiscard]] std::string module_declarations() const
			{
				if ( kind != window::constant )
				{
					return {};
				}
				std::string result = ".const .align 16 .b8 " + table + "["
				    + std::to_string( constant_entries * 16 ) + "] = {";
				std::string_view separator;
				for ( std::size_t entry = 0; entry < constant_entries; ++entry )
				{
					for ( const auto word : constant_entry( entry ) )
					{
						for ( unsigned byte = 0; byte < 8; ++byte )
						{
							result += separator;
							result += std::to_string(
							    ( word >> ( byte * 8 ) ) & 0xff );
							separator = ", ";
						}
					}
				}
				return result + "};\n";
			}

			[[nodiscard]] std::array<std::uint64_t, 2> data(
			    const input& values, std::size_t thread ) const
			{
				if ( kind == window::constant )
				{
					return constant_entry( thread % constant_entries );
				}
				return { values.a, values.b };
			}

			void write_base( std::ostream& out ) const
			{
				const bool slotted = kind != window::local;
				const auto stride = kind == window::constant ? 16 : 32;
				if ( narrow )
				{
					out << "\tmov.u32 %window, " << name() << ";\n";
					if ( slotted )
					{
						out << "\tand.b32 %temp, %index, 31;\n\tmul.lo.u32 "
						       "%temp, %temp, "
						    << stride
						    << ";\n\tadd.u32 %window, %window, %temp;\n";
					}
				}
				else
				{
					out << "\tmov.u64 %memory, " << name() << ";\n";
					if ( slotted )
					{
						out << "\tand.b32 %temp, %index, "
						       "31;\n\tmul.wide.u32 %offset, "
						       "%temp, "
						    << stride
						    << ";\n\tadd.u64 %memory, %memory, %offset;\n";
					}
				}
				if ( kind != window::constant )
				{
					out << "\tst." << storage_of( kind ) << ".u64 [" << base()
					    << "], %raw_a;\n\tst." << storage_of( kind ) << ".u64 ["
					    << base() << "+8], %raw_b;\n";
				}
			}

			void write_adjust( std::ostream& out, int offset ) const
			{
				if ( offset == 0 )
				{
					return;
				}
				if ( narrow )
				{
					out << "\tadd.s32 %window, %window, " << -offset << ";\n";
				}
				else
				{
					out << "\tadd.u64 %memory, %memory, " << -offset << ";\n";
				}
			}

			void apply( form& item ) const
			{
				item.declarations += declarations();
				item.module_declarations = module_declarations();
			}
		};

		window_form make_window( window kind, bool narrow, const std::vector<form>& result )
		{
			return { kind, narrow, "memory_const_" + std::to_string( result.size() ) };
		}

		std::vector<input> window_boundaries( const window_form& place, unsigned bits )
		{
			if ( place.kind == window::constant )
			{
				return { { 0, 0, 0, 0 }, { 0, 0, 0, 1 } };
			}
			return standard_boundaries( bits );
		}

		void window_load( std::vector<form>& result, std::string name, const scalar& type,
		    const window_form& place, int offset )
		{
			auto& item = result.emplace_back( make_form( std::move( name ), type,
			    "%d, " + address( place.base(), offset ), 64 ) );
			place.apply( item );
			item.boundaries = window_boundaries( place, type.bits );
			item.body = [ place, offset ]( const form& loaded, std::ostream& out )
			{
				place.write_base( out );
				place.write_adjust( out, offset );
				write_standard_body( loaded, out );
			};
			item.reference = lane_reference(
			    [ place ]( const form& loaded, const input& values,
			        std::size_t thread ) -> std::uint64_t
			    {
				    return extend( place.data( values, thread )[ 0 ],
				        loaded.type.bits, loaded.type.is_signed );
			    } );
		}

		void window_store( std::vector<form>& result, std::string name, const scalar& type,
		    const window_form& place, int offset )
		{
			auto& item = result.emplace_back( make_form( std::move( name ), type,
			    address( place.base(), offset ) + ", %raw_a", 64 ) );
			place.apply( item );
			item.boundaries = standard_boundaries( type.bits );
			item.body = [ place, offset ]( const form& stored, std::ostream& out )
			{
				const auto storage = storage_of( place.kind );
				place.write_base( out );
				out << "\tmov.b64 %value, " << output_sentinel << ";\n\tst."
				    << storage << ".u64 [" << place.base() << "], %value;\n";
				place.write_adjust( out, offset );
				write_dispatch( out, stored.instruction );
				out << "done:\n\tld." << storage << ".u64 %value, "
				    << address( place.base(), offset )
				    << ";\n\tst.global.u64 [%out], %value;\n";
			};
			item.reference = lane_reference( store );
		}

		void window_vector_load( std::vector<form>& result, std::string name,
		    const scalar& type, unsigned count, const window_form& place )
		{
			const auto layout = layout_of( type, count );
			auto& item = result.emplace_back( make_form( std::move( name ), type,
			    registers( count ) + ", " + address( place.base(), 0 ), 64 ) );
			item.declarations = declarations( layout );
			place.apply( item );
			item.boundaries = place.kind == window::constant
			    ? window_boundaries( place, 64 )
			    : element_boundaries( type.bits );
			item.body = [ layout, place ]( const form& loaded, std::ostream& out )
			{
				write_parity( out );
				place.write_base( out );
				write_initial_registers( out, layout );
				write_dispatch( out, loaded.instruction );
				write_vector_result( out, layout );
			};
			item.reference
			    = [ layout, place ]( const form&, std::span<const input> launch_inputs,
			          std::size_t thread, unsigned guard_mode ) -> std::uint64_t
			{
				const auto& own = launch_inputs[ thread ];
				const auto data = place.data( own, thread );
				std::array<std::uint64_t, 4> values{};
				for ( unsigned index = 0; index < layout.count; ++index )
				{
					values[ index ] = is_active( own, guard_mode )
					    ? extend( bits_at( data[ 0 ], data[ 1 ],
					                  index * layout.element_bits,
					                  layout.element_bits ),
					          layout.element_bits, layout.is_signed )
					        & mask( layout.register_bits )
					    : initial_register( layout, index );
				}
				return combine( layout, values, layout.split() && thread % 2 == 1 );
			};
		}

		void window_vector_store( std::vector<form>& result, std::string name,
		    const scalar& type, unsigned count, const window_form& place )
		{
			const auto layout = layout_of( type, count );
			const auto stored_bits = count * type.bits;
			auto& item = result.emplace_back( make_form( std::move( name ), type,
			    address( place.base(), 0 ) + ", " + registers( count ), 64 ) );
			item.declarations = declarations( layout );
			place.apply( item );
			item.boundaries = element_boundaries( type.bits );
			item.body = [ layout, place, stored_bits ](
			                const form& stored, std::ostream& out )
			{
				const auto storage = storage_of( place.kind );
				write_parity( out );
				place.write_base( out );
				out << "\tmov.b64 %value, " << output_sentinel << ";\n\tst."
				    << storage << ".u64 [" << place.base() << "], %value;\n\tst."
				    << storage << ".u64 [" << place.base() << "+8], %value;\n";
				for ( unsigned index = 0; index < layout.count; ++index )
				{
					const auto position = index * layout.register_bits;
					const auto source = position < 64 ? "%raw_a" : "%raw_b";
					if ( layout.register_bits == 64 )
					{
						out << "\tmov.b64 %e" << index << ", " << source
						    << ";\n";
						continue;
					}
					out << "\tshr.b64 %part, " << source << ", "
					    << position % 64 << ";\n\tcvt.u" << layout.register_bits
					    << ".u64 %e" << index << ", %part;\n";
				}
				write_dispatch( out, stored.instruction );
				out << "done:\n";
				if ( stored_bits > 64 )
				{
					out << "\t@%odd ld." << storage << ".u64 %value, ["
					    << place.base() << "+8];\n\t@!%odd ld." << storage
					    << ".u64 %value, [" << place.base() << "];\n";
				}
				else
				{
					out << "\tld." << storage << ".u64 %value, ["
					    << place.base() << "];\n";
				}
				out << "\tst.global.u64 [%out], %value;\n";
			};
			item.reference
			    = [ layout, stored_bits ]( const form&,
			          std::span<const input> launch_inputs, std::size_t thread,
			          unsigned guard_mode ) -> std::uint64_t
			{
				const auto& values = launch_inputs[ thread ];
				if ( !is_active( values, guard_mode ) )
				{
					return output_sentinel;
				}
				std::array<std::uint64_t, 2> memory{
				    output_sentinel, output_sentinel };
				if ( stored_bits < 64 )
				{
					memory[ 0 ] &= ~mask( stored_bits );
				}
				else
				{
					memory[ 0 ] = 0;
				}
				if ( stored_bits > 64 )
				{
					memory[ 1 ] = 0;
				}
				for ( unsigned index = 0; index < layout.count; ++index )
				{
					const auto element = bits_at( values.a, values.b,
					    index * layout.register_bits, layout.element_bits );
					const auto position = index * layout.element_bits;
					memory[ position / 64 ] |= element << ( position % 64 );
				}
				return memory[ stored_bits > 64 && thread % 2 == 1 ? 1 : 0 ];
			};
		}

		std::uint64_t window_address_reference( const window_form& place,
		    std::span<const input> launch_inputs, std::size_t thread, unsigned guard_mode )
		{
			const auto& values = launch_inputs[ thread ];
			return is_active( values, guard_mode ) ? place.data( values, thread )[ 0 ]
			                                       : 0;
		}

		void write_converted_load( std::ostream& out, std::string_view load )
		{
			out << "done:\n\tsetp.ne.u64 %condition, %d, " << output_sentinel
			    << ";\n\t@%condition " << load << " %value, [%d];\n"
			    << "\t@!%condition mov.u64 %value, 0;\n\tst.global.u64 [%out], "
			       "%value;\n";
		}

		void window_conversions( std::vector<form>& result, window kind )
		{
			const auto address_type = make_scalar( 'u', 64 );
			const auto space = std::string( space_of( kind ) );
			const auto storage = storage_of( kind );
			{
				const auto place = make_window( kind, false, result );
				auto& item = result.emplace_back( make_form(
				    "cvta." + space + ".u64", address_type, "%d, %memory" ) );
				place.apply( item );
				item.boundaries = window_boundaries( place, 64 );
				item.body = [ place ]( const form& converted, std::ostream& out )
				{
					place.write_base( out );
					write_dispatch( out, converted.instruction );
					write_converted_load( out, "ld.u64" );
				};
				item.reference
				    = [ place ]( const form&, std::span<const input> inputs,
				          std::size_t thread, unsigned mode )
				{ return window_address_reference( place, inputs, thread, mode ); };
			}
			{
				const auto place = make_window( kind, false, result );
				auto& item = result.emplace_back( make_form(
				    "cvta.to." + space + ".u64", address_type, "%d, %generic" ) );
				place.apply( item );
				item.boundaries = window_boundaries( place, 64 );
				item.body = [ place, space, storage ](
				                const form& converted, std::ostream& out )
				{
					place.write_base( out );
					out << "\tcvta." << space << ".u64 %generic, %memory;\n";
					write_dispatch( out, converted.instruction );
					write_converted_load( out, "ld." + storage + ".u64" );
				};
				item.reference
				    = [ place ]( const form&, std::span<const input> inputs,
				          std::size_t thread, unsigned mode )
				{ return window_address_reference( place, inputs, thread, mode ); };
			}
			{
				// The generic address of the variable itself equals the converted
				// address of its moved window address.
				const auto place = make_window( kind, false, result );
				auto& item
				    = result.emplace_back( make_form( "cvta." + space + ".u64",
				        address_type, "%d, " + place.name() ) );
				place.apply( item );
				item.boundaries = window_boundaries( place, 64 );
				item.body
				    = [ place, space ]( const form& converted, std::ostream& out )
				{
					write_dispatch( out, converted.instruction );
					out << "done:\n\tmov.u64 %memory, " << place.name()
					    << ";\n\tcvta." << space << ".u64 %generic, %memory;\n"
					    << "\tsetp.eq.u64 %condition, %d, %generic;\n"
					    << "\tselp.u64 %value, 1, 0, %condition;\n"
					    << "\tst.global.u64 [%out], %value;\n";
				};
				item.reference = address_round_trip;
			}
		}

		// Only the matching window reports true (PTX ISA 6.4.1.1).
		void space_tests( std::vector<form>& result )
		{
			const auto address_type = make_scalar( 'u', 64 );
			constexpr std::array<std::string_view, 4> sources{
			    "global", "shared", "local", "const" };
			for ( const std::string_view tested :
			    { "global", "shared", "shared::cta", "local", "const" } )
			{
				for ( const auto source : sources )
				{
					const auto table
					    = "memory_const_" + std::to_string( result.size() );
					auto& item = result.emplace_back(
					    make_form( "isspacep." + std::string( tested ),
					        address_type, "%d, %generic", 1 ) );
					item.declarations
					    = "\t.shared .align 16 .b8 memory_window[16];\n"
					      "\t.local .align 16 .b8 memory_scratch[16];\n";
					item.module_declarations
					    = ".const .align 16 .b8 " + table + "[16];\n";
					item.boundaries = { { 0, 0, 0, 0 }, { 0, 0, 0, 1 } };
					item.body = [ source, table ](
					                const form& tested_form, std::ostream& out )
					{
						if ( source == "global" )
						{
							out << "\tmov.u64 %generic, %in;\n";
						}
						else
						{
							out << "\tmov.u64 %memory, "
							    << ( source == "shared"
							               ? "memory_window"
							               : source == "local"
							               ? "memory_scratch"
							               : table.c_str() )
							    << ";\n\tcvta." << source
							    << ".u64 %generic, %memory;\n";
						}
						write_standard_body( tested_form, out );
					};
					const bool expected = tested.starts_with( source );
					item.reference = lane_reference(
					    [ expected ]( const form&, const input&, std::size_t )
					    { return std::uint64_t{ expected }; } );
				}
			}
		}
	}

	namespace
	{
		constexpr std::uint64_t wide_initial_low = output_sentinel;
		constexpr std::uint64_t wide_initial_high = ~output_sentinel;

		constexpr std::string_view wide_declarations
		    = "\t.reg .b128 %w;\n\t.reg .b64 %low, %high;\n\t.reg .pred %odd;\n";

		// %w starts as (sentinel, ~sentinel) in its (low, high) 64-bit halves.
		void write_wide_initial( std::ostream& out )
		{
			out << "\tmov.b64 %low, " << wide_initial_low << ";\n\tmov.b64 %high, "
			    << wide_initial_high << ";\n\tmov.b128 %w, {%low, %high};\n";
			write_parity( out );
		}

		// .b128 loads report the low half of %w on even and the high half on odd threads.
		void write_wide_result( std::ostream& out )
		{
			out << "done:\n\tmov.b128 {%low, %high}, %w;\n\tselp.b64 %value, %high, "
			       "%low, "
			       "%odd;\n\tst.global.u64 [%out], %value;\n";
		}

		std::uint64_t wide_half(
		    const std::array<std::uint64_t, 2>& data, bool active, std::size_t thread )
		{
			const bool odd = thread % 2 == 1;
			if ( !active )
			{
				return odd ? wide_initial_high : wide_initial_low;
			}
			return data[ odd ? 1 : 0 ];
		}

		form& wide_form( std::vector<form>& result, std::string name, std::string operands,
		    unsigned variants = 0 )
		{
			auto& item = result.emplace_back(
			    make_form( std::move( name ), make_scalar( 'b', 64 ), operands, 64 ) );
			item.declarations = std::string( wide_declarations );
			item.boundaries
			    = variants ? batch_inputs( variants ) : standard_boundaries( 64 );
			return item;
		}

		void wide_payload( form& item )
		{
			item.parameter_type = "align 16 .b8";
			item.parameter_elements = 16;
		}

		void parameter_scalar( std::vector<form>& result, std::string name,
		    const scalar& type, int offset, bool indirect = false )
		{
			auto& item = result.emplace_back( make_form( std::move( name ), type,
			    "%d, " + address( indirect ? "%memory" : "payload", offset ), 64 ) );
			if ( indirect )
			{
				item.target = 60;
				if ( offset >= 8 )
				{
					wide_payload( item );
				}
				item.body = []( const form& loaded, std::ostream& out )
				{
					out << "\tmov.b64 %memory, payload;\n";
					write_standard_body( loaded, out );
				};
			}
			else if ( offset == 0 )
			{
				item.parameter_type = type.name.front() == 'f'
				    ? "u" + std::to_string( type.bits )
				    : type.name;
			}
			item.boundaries = standard_boundaries( type.bits );
			item.reference = lane_reference(
			    [ offset ]( const form& loaded, const input&, std::size_t )
			    {
				    const auto value = bits_at( parameter_value, parameter_high,
				        static_cast<unsigned>( offset ) * 8, loaded.type.bits );
				    return extend( value, loaded.type.bits, loaded.type.is_signed );
			    } );
		}

		// The signed displacement picks the top halfword of either payload word
		// (bytes 6..7 or 14..15).
		void parameter_halfword(
		    std::vector<form>& result, std::string name, const scalar& type )
		{
			auto& item = result.emplace_back(
			    make_form( std::move( name ), type, "%d, [%memory+-2]", 64 ) );
			wide_payload( item );
			item.boundaries = standard_boundaries( 16 );
			item.body = []( const form& loaded, std::ostream& out )
			{
				out << "\tmov.b64 %memory, payload;\n"
				       "\tand.b64 %offset, %raw_a, 8;\n"
				       "\tadd.u64 %offset, %offset, 8;\n"
				       "\tadd.u64 %memory, %memory, %offset;\n";
				write_standard_body( loaded, out );
			};
			item.reference = lane_reference(
			    []( const form&, const input& values, std::size_t )
			    {
				    const auto word
				        = ( values.a & 8 ) != 0 ? parameter_high : parameter_value;
				    return extend( word >> 48, 16, true );
			    } );
		}

		void parameter_elements( std::vector<form>& result, std::string_view space,
		    const access& qualifiers, const scalar& type )
		{
			const bool qualified
			    = !qualifiers.before_space.empty() || !qualifiers.after_space.empty();
			const bool basic = !qualified && space == "param";
			const int bytes = static_cast<int>( type.bits / 8 );
			const auto name = spelling( "ld", space, qualifiers, "", type );
			if ( basic && type.name.front() == 'u' )
			{
				parameter_scalar( result, name, type, 8 - bytes, true );
				parameter_scalar( result, name, type, 16 - bytes, true );
			}
			// call.cc probes these through a window pointer and a device function.
			if ( name != "ld.param::entry.u32" && name != "ld.weak.param::entry.b64" )
			{
				if ( qualified && type.name == "s16" )
				{
					parameter_halfword( result, name, type );
				}
				else
				{
					parameter_scalar(
					    result, name, type, qualified ? 8 - bytes : 0 );
				}
				if ( !basic )
				{
					result.back().target = 70;
				}
				else if ( bytes < 8 )
				{
					parameter_scalar( result, name, type, bytes );
				}
			}
			for ( const unsigned count : { 2u, 4u } )
			{
				const int size = static_cast<int>( count ) * bytes;
				if ( size > 16 )
				{
					continue;
				}
				const auto vector = spelling(
				    "ld", space, qualifiers, count == 2 ? ".v2" : ".v4", type );
				if ( vector == "ld.param::entry.v2.u16" )
				{
					continue; // Indexed array in call.cc.
				}
				vector_load( result, vector, type, count, true,
				    qualified && size < 8 ? 8 - size : 0 );
				if ( size == 16 )
				{
					wide_payload( result.back() );
				}
				if ( !basic )
				{
					result.back().target = 70;
				}
				else if ( size < 8 )
				{
					vector_load( result, vector, type, count, true, 8 - size );
				}
			}
		}

		// ISA 9.7.10.8: both kernel windows allow plain and explicit .weak loads
		// with every cache operator. Implicit call readbacks are not kernel loads:
		// they cannot be predicated and do not test the kernel payload.
		void parameter_loads( std::vector<form>& result )
		{
			const auto types = memory_types();
			const auto wide = make_scalar( 'b', 128 );
			for ( const auto space : { "param", "param::entry" } )
			{
				for ( const auto order : { plain, weak } )
				{
					for ( const auto op :
					    { "", ".ca", ".cg", ".cs", ".lu", ".cv" } )
					{
						const access qualifiers{ order.before_space, op };
						const bool indirect = !order.before_space.empty();
						auto& bits = wide_form( result,
						    spelling( "ld", space, qualifiers, "", wide ),
						    indirect ? "%w, [%memory]" : "%w, [payload]" );
						wide_payload( bits );
						bits.target = 70;
						bits.body = [ indirect ]( const form& item,
						                std::ostream& out )
						{
							write_wide_initial( out );
							if ( indirect )
							{
								out << "\tmov.b64 %memory, "
								       "payload;\n";
							}
							write_dispatch( out, item.instruction );
							write_wide_result( out );
						};
						bits.reference =
						    []( const form&, std::span<const input> inputs,
						        std::size_t thread, unsigned mode )
						{
							return wide_half(
							    { parameter_value, parameter_high },
							    is_active( inputs[ thread ], mode ),
							    thread );
						};
						for ( const auto& type : types )
						{
							parameter_elements(
							    result, space, qualifiers, type );
						}
					}
				}
			}
		}

		void wide_load( std::vector<form>& result, std::string name, bool uniform = false,
		    bool cache_hint = false, unsigned variants = 0 )
		{
			const int offset = variants ? 0 : 16;
			auto& item = wide_form( result, std::move( name ),
			    "%w, " + address( "%memory", offset ) + policy_operand( cache_hint ),
			    variants );
			if ( cache_hint )
			{
				item.declarations += "\t.reg .b64 %policy;\n";
			}
			item.body = [ uniform, cache_hint, offset, variants ](
			                const form& loaded, std::ostream& out )
			{
				write_wide_initial( out );
				write_policy( out, cache_hint );
				out << "\tmov.u64 %memory, %in;\n";
				if ( uniform )
				{
					out << "\tand.b32 %temp, %index, 31;\n\tmul.wide.u32 "
					       "%offset, "
					       "%temp, 32;\n\tsub.u64 %memory, %in, %offset;\n";
				}
				write_memory_base( out, "%memory", offset );
				write_memory_dispatch( out, loaded, variants );
				write_wide_result( out );
			};
			item.reference = [ uniform ]( const form&, std::span<const input> inputs,
			                     std::size_t thread, unsigned mode ) -> std::uint64_t
			{
				const auto& data
				    = inputs[ uniform ? thread & ~std::size_t{ 31 } : thread ];
				return wide_half( { data.a, data.b },
				    is_active( inputs[ thread ], mode ), thread );
			};
		}

		void wide_window_load(
		    std::vector<form>& result, std::string name, const window_form& place )
		{
			auto& item = wide_form( result, std::move( name ), "%w, [%memory]" );
			place.apply( item );
			item.boundaries = window_boundaries( place, 64 );
			item.body = [ place ]( const form& loaded, std::ostream& out )
			{
				write_wide_initial( out );
				place.write_base( out );
				write_dispatch( out, loaded.instruction );
				write_wide_result( out );
			};
			item.reference = [ place ]( const form&, std::span<const input> inputs,
			                     std::size_t thread, unsigned mode ) -> std::uint64_t
			{
				return wide_half( place.data( inputs[ thread ], thread ),
				    is_active( inputs[ thread ], mode ), thread );
			};
		}

		// st.b128 of (a, b) at %out (offset 16) from even threads; the odd thread's output
		// word receives the high half.
		void wide_store( std::vector<form>& result, std::string name,
		    bool cache_hint = false, unsigned variants = 0 )
		{
			const int offset = variants ? 0 : 16;
			auto& item = wide_form( result, std::move( name ),
			    address( "%memory", offset ) + ", %w" + policy_operand( cache_hint ),
			    variants );
			if ( cache_hint )
			{
				item.declarations += "\t.reg .b64 %policy;\n";
			}
			item.body = [ cache_hint, offset, variants ](
			                const form& stored, std::ostream& out )
			{
				write_parity( out );
				out << "\t@%odd bra done;\n\tmov.b128 %w, {%raw_a, %raw_b};\n";
				write_policy( out, cache_hint );
				write_memory_base( out, "%out", offset );
				write_memory_dispatch( out, stored, variants );
				out << "done:\n";
			};
			item.reference = []( const form&, std::span<const input> inputs,
			                     std::size_t thread, unsigned mode ) -> std::uint64_t
			{
				const bool odd = thread % 2 == 1;
				const auto& values = inputs[ thread - ( odd ? 1 : 0 ) ];
				if ( !is_active( values, mode ) )
				{
					return output_sentinel;
				}
				return odd ? values.b : values.a;
			};
		}

		void wide_window_store(
		    std::vector<form>& result, std::string name, const window_form& place )
		{
			auto& item = wide_form( result, std::move( name ), "[%memory], %w" );
			place.apply( item );
			item.body = [ place ]( const form& stored, std::ostream& out )
			{
				const auto storage = storage_of( place.kind );
				write_parity( out );
				place.write_base( out );
				out << "\tmov.b128 %w, {%raw_a, %raw_b};\n\tmov.b64 %value, "
				    << output_sentinel << ";\n\tst." << storage
				    << ".v2.u64 [%memory], {%value, %value};\n";
				write_dispatch( out, stored.instruction );
				out << "done:\n\t@%odd ld." << storage
				    << ".u64 %value, [%memory+8];\n\t@!%odd ld." << storage
				    << ".u64 %value, [%memory];\n\tst.global.u64 [%out], %value;\n";
			};
			item.reference = lane_reference(
			    []( const form&, const input& values, std::size_t thread )
			    { return thread % 2 == 1 ? values.b : values.a; } );
		}

		std::uint64_t wide_element_initial( unsigned bits, unsigned index )
		{
			return ( output_sentinel >> ( index * bits % 64 ) ) & mask( bits );
		}

		std::uint64_t record_word( const input& values, std::size_t word )
		{
			const std::array<std::uint64_t, 4> words{
			    values.a, values.b, values.c, values.guard };
			return words[ word ];
		}

		std::string wide_vector_declarations( unsigned bits )
		{
			return "\t.reg .b" + std::to_string( bits )
			    + " %e<8>;\n\t.reg .b64 %part;\n\t.reg .b32 %quarter;\n\t.reg .pred "
			      "%pick;\n";
		}

		void write_word( std::ostream& out, unsigned bits, unsigned word )
		{
			if ( bits == 64 )
			{
				out << "\tmov.b64 %part, %e" << word << ";\n";
				return;
			}
			out << "\tmov.b64 %part, {%e" << 2 * word << ", %e" << 2 * word + 1
			    << "};\n";
		}

		// Select 32-bit halves of each output word independently of the PTX operand lists.
		// A hole keeps either the initialized register (load) or old memory (store).
		using word_masks = std::array<std::uint8_t, 4>;
		constexpr std::uint8_t low = 1, high = 2, full = low | high;
		constexpr word_masks all_words{ full, full, full, full };

		reference_function wide_vector_reference( bool store_record, word_masks used )
		{
			return [ store_record, used ]( const form&, std::span<const input> inputs,
			           std::size_t thread, unsigned mode ) -> std::uint64_t
			{
				const auto word = thread % 4;
				const auto& values
				    = inputs[ store_record ? thread - word : thread ];
				if ( !is_active( values, mode ) )
				{
					return output_sentinel;
				}
				constexpr std::array<std::uint64_t, 4> masks{
				    0, mask( 32 ), ~mask( 32 ), mask( 64 ) };
				const auto active = masks[ used[ word ] ];
				return ( record_word( values, word ) & active )
				    | ( output_sentinel & ~active );
			};
		}

		// 256-bit .v4 (64-bit) and .v8 (32-bit) loads read the thread's whole input record
		// (a, b, c, guard); thread t reports 64-bit word t % 4 of the elements.
		void wide_vector_load( std::vector<form>& result, std::string name,
		    const scalar& type, bool cache_hint = false, std::string elements = {},
		    word_masks used = all_words, unsigned variants = 0 )
		{
			const unsigned bits = type.bits;
			const unsigned count = 256 / bits;
			if ( elements.empty() )
			{
				elements = registers( count );
			}
			auto& item = result.emplace_back( make_form( std::move( name ), type,
			    elements + ", [%memory]" + policy_operand( cache_hint ), 64 ) );
			item.target = 100;
			item.declarations = wide_vector_declarations( bits );
			if ( cache_hint )
			{
				item.declarations += "\t.reg .b64 %policy;\n";
			}
			item.boundaries
			    = variants ? batch_inputs( variants ) : standard_boundaries( 64 );
			item.body = [ bits, count, cache_hint, variants ](
			                const form& loaded, std::ostream& out )
			{
				write_policy( out, cache_hint );
				for ( unsigned index = 0; index < count; ++index )
				{
					out << "\tmov.b" << bits << " %e" << index << ", "
					    << wide_element_initial( bits, index ) << ";\n";
				}
				out << "\tmov.u64 %memory, %in;\n";
				write_memory_dispatch( out, loaded, variants );
				out << "done:\n\tand.b32 %quarter, %index, 3;\n";
				for ( unsigned word = 0; word < 4; ++word )
				{
					write_word( out, bits, word );
					out << "\tsetp.eq.u32 %pick, %quarter, " << word
					    << ";\n\t@%pick mov.b64 %value, %part;\n";
				}
				out << "\tst.global.u64 [%out], %value;\n";
			};
			item.reference = wide_vector_reference( false, used );
		}

		void prefetched_vectors( std::vector<form>& result, const access& qualifiers,
		    const std::string& hints, bool cache_hint, unsigned target, std::size_t sample )
		{
			constexpr std::string_view kinds = "busf";
			for ( const unsigned count : { 2u, 4u, 8u } )
			{
				const auto suffix = hints + ".v" + std::to_string( count );
				for ( const unsigned bits : { 8u, 16u, 32u, 64u } )
				{
					if ( count == 8 && bits != 32 )
					{
						continue;
					}
					const auto t = make_scalar(
					    kinds[ sample % ( bits < 32 ? 3 : 4 ) ], bits );
					auto name
					    = spelling( "ld", "global", qualifiers, suffix, t );
					if ( count * bits == 256 )
					{
						wide_vector_load(
						    result, std::move( name ), t, cache_hint );
					}
					else
					{
						vector_load( result, std::move( name ), t, count,
						    false, 0, { 0, 1, 2, 3 }, false, cache_hint );
						result.back().target = target;
					}
				}
			}
		}

		// Threads t with t % 4 == 0 store their input record over the output words of
		// threads t..t+3.
		void wide_vector_store( std::vector<form>& result, std::string name,
		    const scalar& type, bool cache_hint = false, std::string elements = {},
		    word_masks used = all_words, unsigned variants = 0 )
		{
			const unsigned bits = type.bits;
			const unsigned count = 256 / bits;
			if ( elements.empty() )
			{
				elements = registers( count );
			}
			auto& item = result.emplace_back( make_form( std::move( name ), type,
			    "[%memory], " + elements + policy_operand( cache_hint ), 64 ) );
			item.target = 100;
			item.declarations = wide_vector_declarations( bits );
			if ( cache_hint )
			{
				item.declarations += "\t.reg .b64 %policy;\n";
			}
			item.boundaries
			    = variants ? batch_inputs( variants ) : standard_boundaries( 64 );
			item.body = [ bits, cache_hint, variants ](
			                const form& stored, std::ostream& out )
			{
				write_policy( out, cache_hint );
				out << "\tand.b32 %quarter, %index, 3;\n\tsetp.ne.u32 %pick, "
				       "%quarter, "
				       "0;\n\t@%pick bra done;\n";
				constexpr std::array<std::string_view, 4> words{
				    "%raw_a", "%raw_b", "%raw_c", "%raw_guard" };
				for ( unsigned word = 0; word < 4; ++word )
				{
					if ( bits == 64 )
					{
						out << "\tmov.b64 %e" << word << ", "
						    << words[ word ] << ";\n";
					}
					else
					{
						out << "\tmov.b64 {%e" << 2 * word << ", %e"
						    << 2 * word + 1 << "}, " << words[ word ]
						    << ";\n";
					}
				}
				out << "\tmov.u64 %memory, %out;\n";
				write_memory_dispatch( out, stored, variants );
				out << "done:\n";
			};
			item.reference = wide_vector_reference( true, used );
		}

		void partial_vectors( std::vector<form>& result )
		{
			const auto b64 = make_scalar( 'b', 64 );
			const auto b32 = make_scalar( 'b', 32 );
			const auto u32 = make_scalar( 'u', 32 );
			wide_vector_load( result, "ld.global.v4.b64", b64, false,
			    "{_, %e1, _, %e3}", { 0, full, 0, full } );
			wide_vector_store( result, "st.global.v4.b64", b64, false,
			    "{%e0, _, %e2, _}", { full, 0, full, 0 } );
			wide_vector_load(
			    result, "ld.v4.b64", b64, false, "{_, _, %e2, _}", { 0, 0, full, 0 } );
			wide_vector_store(
			    result, "st.v4.b64", b64, false, "{_, _, _, %e3}", { 0, 0, 0, full } );

			wide_vector_load( result, "ld.v8.b32", b32, false,
			    "{_, %e1, %e2, _, _, %e5, _, %e7}", { high, low, high, high } );
			wide_vector_store( result, "st.v8.b32", b32, false,
			    "{%e0, _, _, %e3, %e4, %e5, _, _}", { low, high, full, 0 } );
			wide_vector_load( result, "ld.acquire.sys.global.L2::evict_first.v8.b32",
			    b32, false, "{%e0, _, _, %e3, _, _, %e6, _}", { low, high, 0, low } );
			wide_vector_store( result, "st.release.gpu.global.L2::evict_last.v8.b32",
			    b32, false, "{_, %e1, %e2, _, _, _, %e6, %e7}",
			    { high, low, 0, full } );

			wide_vector_load( result, "ld.global.nc.L2::evict_first.v8.u32", u32, false,
			    "{_, _, %e2, %e3, _, %e5, _, _}", { 0, full, high, 0 } );
			wide_vector_load( result, "ld.global.nc.ca.L2::cache_hint.v8.u32", u32,
			    true, "{_, _, _, _, _, %e5, _, _}", { 0, 0, high, 0 } );
			result.back().spelling = "ld.global.ca.nc.L2::cache_hint.v8.u32";
			wide_vector_store( result,
			    "st.global.L1::evict_unchanged.L2::evict_last.L2::cache_hint.v8.u32",
			    u32, true, "{_, %e1, _, _, _, _, _, _}", { high, 0, 0, 0 } );
		}

		void literal_vectors( std::vector<form>& result )
		{
			const auto u32 = make_scalar( 'u', 32 );
			vector_store( result, "st.global.v2.u32", u32, 2, false, "{%e0, 1}" );
			result.back().reference
			    = lane_reference( []( const form&, const input& values, std::size_t )
			        { return ( values.a & mask( 32 ) ) | 0x100000000ull; } );

			vector_store( result, "st.global.v4.s8", make_scalar( 's', 8 ), 4, false,
			    "{-1, -2, 3, 4}" );
			result.back().reference
			    = lane_reference( []( const form&, const input&, std::size_t )
			        { return ( output_sentinel & ~mask( 32 ) ) | 0x0403feffull; } );

			vector_store( result, "st.global.v4.b16", make_scalar( 'b', 16 ), 4, false,
			    "{0x1234, 0x4567, 0x89ab, 0xcdef}" );
			result.back().reference
			    = lane_reference( []( const form&, const input&, std::size_t )
			        { return 0xcdef89ab45671234ull; } );

			vector_store( result, "st.global.v4.f32", make_scalar( 'f', 32 ), 4, false,
			    "{1.0, 2.0, 0f3f800000, 0f80000000}" );
			result.back().reference
			    = []( const form&, std::span<const input> inputs, std::size_t thread,
			          unsigned mode ) -> std::uint64_t
			{
				if ( !is_active( inputs[ thread - thread % 2 ], mode ) )
				{
					return output_sentinel;
				}
				return thread % 2 == 0 ? 0x400000003f800000ull
				                       : 0x800000003f800000ull;
			};

			wide_vector_store(
			    result, "st.global.v8.u32", u32, false, "{0, _, 3, _, 5, 6, _, 8}" );
			result.back().reference
			    = []( const form&, std::span<const input> inputs, std::size_t thread,
			          unsigned mode ) -> std::uint64_t
			{
				constexpr auto upper = output_sentinel & ~mask( 32 );
				constexpr std::array<std::uint64_t, 4> expected{ upper, upper | 3,
				    0x600000005ull,
				    ( output_sentinel & mask( 32 ) ) | 0x800000000ull };
				const auto word = thread % 4;
				return is_active( inputs[ thread - word ], mode ) ? expected[ word ]
				                                                  : output_sentinel;
			};
		}

		// .param::entry and .param name the same kernel window (PTX ISA 9.7.10.22/23).
		void entry_window( std::vector<form>& result )
		{
			const auto add
			    = [ & ]( std::string_view instruction, std::string_view suffix,
			          unsigned bits, std::uint64_t expected )
			{
				auto& item = result.emplace_back( make_form(
				    std::string( instruction.substr( 0, instruction.find( ' ' ) ) ),
				    make_scalar( 'b', 64 ), "", bits ) );
				item.instruction = std::string( instruction );
				item.declarations = "\t.reg .pred %unset, %differs;\n";
				item.boundaries = standard_boundaries( 64 );
				item.body = [ suffix = std::string( suffix ) ](
				                const form& probe, std::ostream& out )
				{
					out << "\tmov.b64 %memory, payload;\n\tcvta.param.u64 "
					       "%generic, "
					       "%memory;\n";
					write_dispatch( out, probe.instruction );
					out << "done:\n" << suffix;
					write_value( out, probe );
					out << "\tst.global.u64 [%out], %value;\n";
				};
				item.reference = lane_reference(
				    [ expected ]( const form&, const input&, std::size_t )
				    { return expected; } );
			};
			const auto sentinel = std::to_string( output_sentinel );
			add( "cvta.param::entry.u64 %d, payload;",
			    "\tsetp.eq.b64 %unset, %d, " + sentinel
			        + ";\n\t@!%unset ld.u64 %d, [%d];\n",
			    64, parameter_value );
			add( "cvta.to.param::entry.u64 %d, %generic;",
			    "\tsetp.eq.b64 %unset, %d, " + sentinel
			        + ";\n\t@%unset bra unset;\n\tsetp.ne.b64 %differs, %d, %memory;\n"
			          "\tld.param.u64 %d, [%d];\n\t@%differs xor.b64 %d, %d, "
			          "1;\nunset:\n",
			    64, parameter_value );
			add( "isspacep.param::entry %d, %generic;", "", 1, 1 );
			add( "isspacep.param::entry %d, %out;", "", 1, 0 );
		}

		// Ordinary input/output buffers only: check the requested bytes, not side
		// effects of real devices. The input remains read-only for the entire launch.
		void proxy_forms( std::vector<form>& result )
		{
			const auto types = memory_types();
			for ( const std::string space : { ".global", "" } )
			{
				for ( const auto& type : types )
				{
					scalar_load( result,
					    "ld" + space + "." + type.name + ".proxy::readonly",
					    type, 0 )
					    .target = 90;
				}
				for ( const bool ordered : { false, true } )
				{
					const auto ld = ( ordered ? "ld.mmio.acquire.sys"
					                          : "ld.mmio.relaxed.sys" )
					    + space + ".";
					const auto st = ( ordered ? "st.mmio.release.sys"
					                          : "st.mmio.relaxed.sys" )
					    + space + ".";
					for ( const auto& type : types )
					{
						scalar_load( result, ld + type.name, type, 0 )
						    .target = 75;
						scalar_store( result, st + type.name, type, 0 );
						result.back().target = 75;
					}
					wide_load( result, ld + "b128" );
					result.back().target = 75;
					wide_store( result, st + "b128" );
					result.back().target = 75;
				}
			}
			const auto word = make_scalar( 'u', 32 );
			for ( const auto name : { "ld.global.u32", "ld.u32", "ld.global.cg.u32" } )
			{
				auto& item = scalar_load( result, name, word, 0 );
				item.instruction.insert( item.instruction.size() - 1, ".unified" );
				item.target = 90;
			}
			vector_load( result, "ld.global.v2.u32", word, 2, false, 0 );
			auto& item = result.back();
			item.instruction.insert( item.instruction.size() - 1, ".unified" );
			item.target = 90;
		}

		void priority_forms( std::vector<form>& result )
		{
			const auto byte = make_scalar( 's', 8 );
			const auto word = make_scalar( 'u', 32 );
			const auto dword = make_scalar( 'f', 64 );
			for ( const std::string space : { ".global", "", ".global.nc" } )
			{
				const auto ld = "ld" + space;
				const auto st = "st" + space;
				const bool nc = space == ".global.nc";
				scalar_load( result, ld + ".L1::evict_unchanged.s8", byte, 8 )
				    .target = 75;
				wide_load( result, ld + ".L1::evict_unchanged.L2::cache_hint.b128",
				    false, true );
				if ( !nc )
				{
					scalar_store(
					    result, st + ".L1::evict_unchanged.s8", byte, 8 );
					result.back().target = 75;
					wide_store( result,
					    st + ".L1::evict_unchanged.L2::cache_hint.b128", true );
				}
				for ( const std::string l1 : { "", ".L1::evict_normal",
				          ".L1::evict_unchanged", ".L1::evict_first",
				          ".L1::evict_last", ".L1::no_allocate" } )
				{
					vector_load( result, ld + l1 + ".L2::cache_hint.v2.s8",
					    byte, 2, false, 0, { 0, 1, 2, 3 }, false, true );
					if ( !nc )
					{
						vector_store( result,
						    st + l1 + ".L2::cache_hint.v2.s8", byte, 2,
						    true );
					}
					if ( !l1.empty() )
					{
						vector_load( result, ld + l1 + ".v4.u32", word, 4,
						    false, 0 );
						result.back().target = 75;
						if ( !nc )
						{
							vector_store(
							    result, st + l1 + ".v4.u32", word, 4 );
							result.back().target = 75;
						}
					}
				}
				for ( const std::string l2 :
				    { ".L2::evict_normal", ".L2::evict_first", ".L2::evict_last" } )
				{
					const auto both
					    = ".L1::evict_unchanged" + l2 + ".L2::cache_hint";
					wide_vector_load( result, ld + l2 + ".v8.u32", word );
					wide_vector_load(
					    result, ld + both + ".L2::256B.v4.f64", dword, true );
					if ( !nc )
					{
						wide_vector_store(
						    result, st + l2 + ".v4.f64", dword );
						wide_vector_store(
						    result, st + both + ".v8.u32", word, true );
					}
				}
			}
		}

		void ordered_forms( std::vector<form>& result )
		{
			const auto byte = make_scalar( 's', 8 );
			const auto word = make_scalar( 'b', 32 );
			for ( const std::string space : { ".global", "" } )
			{
				vector_load( result, "ld.volatile" + space + ".L2::128B.v4.s8",
				    byte, 4, false, 0 );
				result.back().target = 75;
				vector_store( result, "st.volatile" + space + ".v4.s8", byte, 4 );
				result.back().target = 75;
				for ( const std::string scope :
				    { ".cta", ".gpu", ".sys", ".cluster" } )
				{
					const unsigned target = scope == ".cluster" ? 90u : 80u;
					for ( const bool ordered : { false, true } )
					{
						const auto ld
						    = ( ordered ? "ld.acquire" : "ld.relaxed" )
						    + scope + space;
						const auto st
						    = ( ordered ? "st.release" : "st.relaxed" )
						    + scope + space;
						scalar_load( result,
						    ld
						        + ".L1::evict_last.L2::cache_hint.L2::64B."
						          "s8",
						    byte, 0, true )
						    .target = target;
						scalar_store( result,
						    st + ".L1::evict_first.L2::cache_hint.s8", byte,
						    0, true );
						result.back().target = target;
						vector_load( result, ld + ".L2::cache_hint.v2.b32",
						    word, 2, false, 0, { 0, 1, 2, 3 }, false,
						    true );
						result.back().target = target;
						vector_store( result, st + ".L2::cache_hint.v2.b32",
						    word, 2, true );
						result.back().target = target;
					}
				}
				wide_vector_load(
				    result, "ld.relaxed.cluster" + space + ".v8.b32", word );
				wide_vector_store(
				    result, "st.release.cluster" + space + ".v8.b32", word );
				wide_vector_load( result,
				    "ld.acquire.sys" + space + ".L2::evict_first.v8.b32", word );
				wide_vector_store( result,
				    "st.release.gpu" + space + ".L2::evict_last.v8.b32", word );
			}
		}

		void cache_operator_forms( std::vector<form>& result )
		{
			const auto word = make_scalar( 'u', 32 );
			const auto byte = make_scalar( 's', 8 );
			for ( const std::string space : { ".global", "" } )
			{
				for ( const std::string op : { ".ca", ".cg", ".cs", ".lu", ".cv" } )
				{
					scalar_load(
					    result, "ld.weak" + space + op + ".u32", word, 8 )
					    .target = 75;
					vector_load( result,
					    "ld" + space + op + ".L2::cache_hint.L2::128B.v4.s8",
					    byte, 4, false, 0, { 0, 1, 2, 3 }, false, true );
				}
				for ( const std::string op : { ".wb", ".cg", ".cs", ".wt" } )
				{
					scalar_store(
					    result, "st.weak" + space + op + ".s8", byte, 8 );
					result.back().target = 75;
					vector_store( result,
					    "st" + space + op + ".L2::cache_hint.v4.u32", word, 4,
					    true );
				}
				wide_store(
				    result, "st.weak" + space + ".wt.L2::cache_hint.b128", true );
				wide_load( result, "ld.weak" + space + ".cv.L2::cache_hint.b128",
				    false, true );
			}
			for ( const std::string op : { ".ca.nc", ".cg.nc", ".cs.nc" } )
			{
				scalar_load( result, "ld.global" + op + ".L2::256B.u32", word, 8 );
				wide_vector_load( result,
				    "ld.global" + op + ".L2::cache_hint.v8.u32", word, true );
			}
		}

		void window_cache_examples( std::vector<form>& result )
		{
			const auto word = make_scalar( 'u', 32 );
			const auto byte = make_scalar( 's', 8 );
			for ( const auto kind : windows )
			{
				const auto space = std::string( space_of( kind ) );
				window_load( result, "ld." + space + ".lu.s8", byte,
				    make_window( kind, true, result ), 0 );
				window_vector_load( result, "ld.weak." + space + ".cg.v2.u32", word,
				    2, make_window( kind, false, result ) );
				if ( kind == window::constant )
				{
					continue;
				}
				window_store( result, "st." + space + ".cs.s8", byte,
				    make_window( kind, false, result ), 0 );
				window_vector_store( result, "st.weak." + space + ".wt.v2.u32",
				    word, 2, make_window( kind, true, result ) );
				window_vector_load( result, "ld.volatile." + space + ".v2.u32",
				    word, 2, make_window( kind, true, result ) );
				window_vector_store( result, "st.volatile." + space + ".v2.u32",
				    word, 2, make_window( kind, false, result ) );
				if ( kind != window::local )
				{
					window_vector_load( result,
					    "ld.acquire.cluster." + space + ".v2.u32", word, 2,
					    make_window( kind, true, result ) );
					result.back().target = 90;
					window_vector_store( result,
					    "st.relaxed.cluster." + space + ".v2.u32", word, 2,
					    make_window( kind, false, result ) );
					result.back().target = 90;
				}
			}
		}

		// Split results select the half by thread parity. Reverse alternate guard
		// pairs so both halves see both guards, retaining each input pair.
		void split_window_guards( form& item, window kind )
		{
			if ( kind == window::constant )
			{
				item.boundaries = { { 0, 0, 0, 0 }, { 0, 0, 0, 1 }, { 0, 0, 0, 1 },
				    { 0, 0, 0, 0 } };
				return;
			}
			for ( std::size_t i = 2; i + 1 < item.boundaries.size(); i += 4 )
			{
				std::swap( item.boundaries[ i ], item.boundaries[ i + 1 ] );
			}
		}

		void add_window_access( std::vector<form>& result, const scalar& type,
		    unsigned count, window kind, bool store_op, std::string name )
		{
			const auto place = make_window( kind, false, result );
			if ( type.bits == 128 )
			{
				const auto add = store_op ? wide_window_store : wide_window_load;
				add( result, std::move( name ), place );
			}
			else if ( count == 1 )
			{
				const auto add = store_op ? window_store : window_load;
				add( result, std::move( name ), type, place, 0 );
				return;
			}
			else
			{
				const auto add
				    = store_op ? window_vector_store : window_vector_load;
				add( result, std::move( name ), type, count, place );
			}
			split_window_guards( result.back(), kind );
		}

		void window_matrix( std::vector<form>& result )
		{
			const auto first = result.size();
			window_cache_examples( result );
			std::unordered_set<std::string> examples;
			for ( auto index = first; index < result.size(); ++index )
			{
				examples.insert( result[ index ].spelling );
			}

			auto types = memory_types();
			types.push_back( make_scalar( 'b', 128 ) );
			for ( const auto& type : types )
			{
				for ( const unsigned count : { 1u, 2u, 4u } )
				{
					if ( count * type.bits > 128 )
					{
						continue;
					}
					const auto vector = count == 1 ? ""
					    : count == 2               ? ".v2"
					                               : ".v4";
					for ( const auto kind : windows )
					{
						const auto emit
						    = [ & ]( bool store_op, access qualifiers )
						{
							auto name
							    = spelling( store_op ? "st" : "ld",
							        space_of( kind ), qualifiers,
							        vector, type );
							if ( examples.contains( name ) )
							{
								return;
							}
							add_window_access( result, type, count,
							    kind, store_op, std::move( name ) );
							if ( qualifiers.before_space.ends_with(
							         ".cluster" ) )
							{
								result.back().target = 90;
							}
						};
						const bool writable = kind != window::constant;
						for ( const auto order : { plain, weak } )
						{
							for ( const auto op :
							    { ".ca", ".cg", ".cs", ".lu", ".cv" } )
							{
								emit( false,
								    { order.before_space, op } );
							}
							if ( writable )
							{
								for ( const auto op :
								    { ".wb", ".cg", ".cs", ".wt" } )
								{
									emit( true,
									    { order.before_space,
									        op } );
								}
							}
						}
						if ( count == 1 && type.bits != 128 )
						{
							continue;
						}
						if ( type.bits == 128 )
						{
							emit( false, plain );
							emit( false, weak );
							if ( writable )
							{
								emit( true, plain );
								emit( true, weak );
							}
						}
						if ( !writable )
						{
							continue;
						}
						for ( const bool store_op : { false, true } )
						{
							for ( const auto& order : store_op
							        ? window_store_accesses
							        : window_load_accesses )
							{
								if ( order.before_space != ".weak"
								    && permitted( kind, order ) )
								{
									emit( store_op, order );
								}
							}
							if ( kind != window::local )
							{
								emit( store_op,
								    { ".relaxed.cluster", "" } );
								emit( store_op,
								    { store_op ? ".release.cluster"
								               : ".acquire.cluster",
								        "" } );
							}
						}
					}
				}
			}
		}

		void wide_forms( std::vector<form>& result )
		{
			constexpr std::array<access, 18> global_loads{ { plain, weak, { "", ".ca" },
			    { "", ".cg" }, { "", ".cs" }, { "", ".lu" }, { "", ".cv" },
			    non_coherent, { "", ".ca.nc" }, { "", ".cg.nc" }, { "", ".cs.nc" },
			    { ".volatile", "" }, { ".relaxed.cta", "" }, { ".relaxed.gpu", "" },
			    { ".relaxed.sys", "" }, { ".acquire.cta", "" }, { ".acquire.gpu", "" },
			    { ".acquire.sys", "" } } };
			constexpr std::array<access, 13> global_stores{ { plain, weak,
			    { "", ".wb" }, { "", ".cg" }, { "", ".cs" }, { "", ".wt" },
			    { ".volatile", "" }, { ".relaxed.cta", "" }, { ".relaxed.gpu", "" },
			    { ".relaxed.sys", "" }, { ".release.cta", "" }, { ".release.gpu", "" },
			    { ".release.sys", "" } } };
			const auto wide = make_scalar( 'b', 128 );
			for ( const auto& qualifiers : global_loads )
			{
				wide_load(
				    result, spelling( "ld", "global", qualifiers, "", wide ) );
				if ( qualifiers.after_space.empty() )
				{
					wide_load(
					    result, spelling( "ld", "", qualifiers, "", wide ) );
				}
			}
			for ( const auto& qualifiers : global_stores )
			{
				wide_store(
				    result, spelling( "st", "global", qualifiers, "", wide ) );
				if ( qualifiers.after_space.empty() )
				{
					wide_store(
					    result, spelling( "st", "", qualifiers, "", wide ) );
				}
			}
			wide_load( result, "ldu.global.b128", true );
			wide_load( result, "ldu.b128", true );
			constexpr std::array<std::string_view, 5> level1_hints{ "",
			    ".L1::evict_normal", ".L1::evict_first", ".L1::evict_last",
			    ".L1::no_allocate" };
			for ( const auto& qualifiers : { plain, weak, non_coherent } )
			{
				for ( const auto level1 : level1_hints )
				{
					for ( const bool cache_hint : { false, true } )
					{
						const auto hints = std::string( level1 )
						    + ( cache_hint ? ".L2::cache_hint" : "" );
						for ( const bool prefetch : { false, true } )
						{
							if ( !hints.empty() || prefetch )
							{
								wide_load( result,
								    spelling( "ld", "global",
								        qualifiers,
								        hints
								            + ( prefetch
								                    ? ".L2::256B"
								                    : "" ),
								        wide ),
								    false, cache_hint );
							}
						}
						if ( qualifiers.after_space.empty()
						    && !hints.empty() )
						{
							wide_store( result,
							    spelling( "st", "global", qualifiers,
							        hints, wide ),
							    cache_hint );
						}
					}
				}
			}
			const std::array<scalar, 8> wide_elements{ make_scalar( 'b', 64 ),
			    make_scalar( 'u', 64 ), make_scalar( 's', 64 ), make_scalar( 'f', 64 ),
			    make_scalar( 'b', 32 ), make_scalar( 'u', 32 ), make_scalar( 's', 32 ),
			    make_scalar( 'f', 32 ) };
			std::size_t rotation = 0;
			for ( const auto& qualifiers : global_loads )
			{
				if ( !qualifiers.before_space.empty()
				    && qualifiers.before_space != ".weak" )
				{
					continue;
				}
				for ( const bool eight : { false, true } )
				{
					const auto& t
					    = wide_elements[ ( eight ? 4 : 0 ) + rotation++ % 4 ];
					wide_vector_load( result,
					    spelling( "ld", "global", qualifiers,
					        eight ? ".v8" : ".v4", t ),
					    t );
				}
			}
			for ( const auto& qualifiers : global_stores )
			{
				if ( !qualifiers.before_space.empty()
				    && qualifiers.before_space != ".weak" )
				{
					continue;
				}
				for ( const bool eight : { false, true } )
				{
					const auto& t
					    = wide_elements[ ( eight ? 4 : 0 ) + rotation++ % 4 ];
					wide_vector_store( result,
					    spelling( "st", "global", qualifiers,
					        eight ? ".v8" : ".v4", t ),
					    t );
				}
			}
			for ( const auto& t : wide_elements )
			{
				const auto vector = t.bits == 64 ? ".v4" : ".v8";
				wide_vector_load(
				    result, spelling( "ld", "global", plain, vector, t ), t );
				wide_vector_store(
				    result, spelling( "st", "global", plain, vector, t ), t );
				for ( const auto& qualifiers : { plain, weak } )
				{
					wide_vector_load( result,
					    spelling( "ld", "", qualifiers, vector, t ), t );
					wide_vector_store( result,
					    spelling( "st", "", qualifiers, vector, t ), t );
				}
			}
			const std::array<access, 3> cached{
			    { { "", ".ca.nc" }, { "", ".cg.nc" }, { "", ".cs.nc" } } };
			for ( const auto& qualifiers : cached )
			{
				for ( const auto& t : memory_types() )
				{
					scalar_load( result,
					    spelling( "ld", "global", qualifiers, "", t ), t, 8 );
				}
				for ( const auto& [ kind, bits, count ] :
				    { std::tuple{ 'u', 8u, 4u }, std::tuple{ 's', 16u, 2u },
				        std::tuple{ 'b', 32u, 4u }, std::tuple{ 'f', 64u, 2u },
				        std::tuple{ 's', 8u, 2u }, std::tuple{ 'f', 32u, 4u } } )
				{
					const auto t = make_scalar( kind, bits );
					vector_load( result,
					    spelling( "ld", "global", qualifiers,
					        count == 2 ? ".v2" : ".v4", t ),
					    t, count, false, 0 );
				}
			}
			entry_window( result );
		}

		void append_batch( std::vector<form>& result, memory_batch& batch )
		{
			const auto variants = static_cast<unsigned>( batch.spellings.size() );
			auto& name = batch.spellings.front();
			const auto& type = batch.type;
			if ( batch.count * type.bits == 256 )
			{
				const auto probe
				    = batch.store ? wide_vector_store : wide_vector_load;
				probe( result, std::move( name ), type, batch.policy, {}, all_words,
				    variants );
			}
			else if ( type.bits == 128 )
			{
				if ( batch.store )
				{
					wide_store(
					    result, std::move( name ), batch.policy, variants );
				}
				else
				{
					wide_load( result, std::move( name ), false, batch.policy,
					    variants );
				}
			}
			else if ( batch.count > 1 )
			{
				if ( batch.store )
				{
					vector_store( result, std::move( name ), type, batch.count,
					    batch.policy, {}, variants );
				}
				else
				{
					vector_load( result, std::move( name ), type, batch.count,
					    false, 0, { 0, 1, 2, 3 }, false, batch.policy,
					    variants );
				}
			}
			else if ( batch.store )
			{
				scalar_store(
				    result, std::move( name ), type, 0, batch.policy, variants );
			}
			else
			{
				scalar_load(
				    result, std::move( name ), type, 0, batch.policy, variants );
			}

			auto& item = result.back();
			item.target = batch.target;
			const auto operands = item.instruction.size() - item.spelling.size();
			const auto remaining = std::span( batch.spellings ).subspan( 1 );
			auto size = item.instruction.size();
			for ( const auto& opcode : remaining )
			{
				size += opcode.size() + operands;
			}
			item.instruction.reserve( size );
			for ( const auto& opcode : remaining )
			{
				item.instruction += opcode;
				item.instruction.append(
				    item.instruction, item.spelling.size(), operands );
			}
		}
	}

	std::vector<form> memory_forms()
	{
		std::vector<form> result;
		for ( const auto& t : memory_types() )
		{
			const auto bits = t.bits;
			for ( const int offset : { 0, 8, -8 } )
			{
				for ( const auto& qualifiers : { plain, non_coherent } )
				{
					scalar_load( result,
					    spelling( "ld", "global", qualifiers, "", t ), t,
					    offset );
				}
				scalar_store(
				    result, spelling( "st", "global", plain, "", t ), t, offset );
			}
			for ( const auto& qualifiers : scalar_load_accesses )
			{
				scalar_load(
				    result, spelling( "ld", "global", qualifiers, "", t ), t, 8 );
			}
			for ( const auto& qualifiers : scalar_store_accesses )
			{
				scalar_store(
				    result, spelling( "st", "global", qualifiers, "", t ), t, 8 );
			}
			for ( const unsigned count : { 2u, 4u } )
			{
				const auto vector = count == 2 ? ".v2" : ".v4";
				if ( count * bits <= 128 )
				{
					for ( const auto& qualifiers : vector_load_accesses )
					{
						vector_load( result,
						    spelling(
						        "ld", "global", qualifiers, vector, t ),
						    t, count, false, 0 );
					}
					for ( const auto& qualifiers : vector_store_accesses )
					{
						vector_store( result,
						    spelling(
						        "st", "global", qualifiers, vector, t ),
						    t, count );
					}
				}
			}
		}
		const auto word = make_scalar( 'u', 32 );
		vector_load( result, "ld.global.v2.u32", word, 2, false, 0, { 0, 0 } );
		vector_load(
		    result, "ld.param.v4.u16", make_scalar( 'u', 16 ), 4, true, 0, { 1, 3, 1, 2 } );
		const auto address_type = make_scalar( 'u', 64 );
		const auto boundaries = standard_boundaries( address_type.bits );
		auto& to_global = result.emplace_back(
		    make_form( "cvta.to.global.u64", address_type, "%d, %generic" ) );
		to_global.boundaries = boundaries;
		to_global.body = []( const form& converted, std::ostream& out )
		{
			write_address_setup( out, "\tcvta.to.global.u64 %d, %d;\n" );
			write_dispatch( out, converted.instruction );
			write_address_check( out, "\tcvta.global.u64 %d, %d;\n" );
		};
		to_global.reference = address_round_trip;
		auto& to_generic = result.emplace_back(
		    make_form( "cvta.global.u64", address_type, "%d, %global" ) );
		to_generic.boundaries = boundaries;
		to_generic.body = []( const form& converted, std::ostream& out )
		{
			write_address_setup( out, "\tcvta.to.global.u64 %global, %generic;\n" );
			write_dispatch( out, converted.instruction );
			write_address_check( out, "" );
		};
		to_generic.reference = address_round_trip;
		for ( const auto& t : memory_types() )
		{
			const auto bits = t.bits;
			for ( const int offset : { 0, 8, -8 } )
			{
				scalar_load(
				    result, spelling( "ld", "", plain, "", t ), t, offset );
				scalar_store(
				    result, spelling( "st", "", plain, "", t ), t, offset );
			}
			for ( const auto& qualifiers : window_load_accesses )
			{
				scalar_load(
				    result, spelling( "ld", "", qualifiers, "", t ), t, 8 );
			}
			for ( const auto& qualifiers : window_store_accesses )
			{
				scalar_store(
				    result, spelling( "st", "", qualifiers, "", t ), t, 8 );
			}
			for ( const auto kind : windows )
			{
				const auto space = space_of( kind );
				const bool writable = kind != window::constant;
				for ( const bool narrow : { false, true } )
				{
					const auto offsets = !narrow && kind == window::shared
					    ? std::vector<int>{ 0, 8, -8 }
					    : std::vector<int>{ 8 };
					for ( const int offset : offsets )
					{
						window_load( result,
						    spelling( "ld", space, plain, "", t ), t,
						    make_window( kind, narrow, result ), offset );
						if ( writable )
						{
							window_store( result,
							    spelling( "st", space, plain, "", t ),
							    t, make_window( kind, narrow, result ),
							    offset );
						}
					}
				}
				for ( const auto& qualifiers : window_load_accesses )
				{
					if ( permitted( kind, qualifiers ) )
					{
						window_load( result,
						    spelling( "ld", space, qualifiers, "", t ), t,
						    make_window( kind, false, result ), 8 );
					}
				}
				for ( const auto& qualifiers : window_store_accesses )
				{
					if ( writable && permitted( kind, qualifiers ) )
					{
						window_store( result,
						    spelling( "st", space, qualifiers, "", t ), t,
						    make_window( kind, false, result ), 8 );
					}
				}
			}
			for ( const unsigned count : { 2u, 4u } )
			{
				if ( count * bits > 128 )
				{
					continue;
				}
				const auto vector = count == 2 ? ".v2" : ".v4";
				for ( const auto& qualifiers : { plain, weak } )
				{
					vector_load( result,
					    spelling( "ld", "", qualifiers, vector, t ), t, count,
					    false, 0 );
					vector_store( result,
					    spelling( "st", "", qualifiers, vector, t ), t, count );
					for ( const auto kind : windows )
					{
						const auto space = space_of( kind );
						window_vector_load( result,
						    spelling( "ld", space, qualifiers, vector, t ),
						    t, count, make_window( kind, false, result ) );
						if ( kind != window::constant )
						{
							window_vector_store( result,
							    spelling( "st", space, qualifiers,
							        vector, t ),
							    t, count,
							    make_window( kind, false, result ) );
						}
					}
				}
			}
		}
		window_vector_load( result, "ld.shared.v4.u32", make_scalar( 'u', 32 ), 4,
		    make_window( window::shared, true, result ) );
		for ( const auto kind : windows )
		{
			window_conversions( result, kind );
		}
		space_tests( result );
		constexpr std::array<std::string_view, 5> level1_hints{ "", ".L1::evict_normal",
		    ".L1::evict_first", ".L1::evict_last", ".L1::no_allocate" };
		for ( const auto& t : memory_types() )
		{
			for ( const std::string_view space : { "global", "" } )
			{
				uniform_load( result, spelling( "ldu", space, plain, "", t ), t );
				for ( const unsigned count : { 2u, 4u } )
				{
					if ( count * t.bits <= 128 )
					{
						vector_load( result,
						    spelling( "ldu", space, plain,
						        count == 2 ? ".v2" : ".v4", t ),
						    t, count, false, 0, { 0, 1, 2, 3 }, true );
					}
				}
			}
		}
		// CUDA selects overloads by width, so type classes can rotate across hints.
		const auto types = memory_types();
		std::size_t combination = 0;
		const auto sampled = [ & ]( auto&& emit_form )
		{
			for ( std::size_t width = 0; width < 4; ++width )
			{
				emit_form( types[ ( combination + width ) % 3 * 4 + width ] );
			}
			emit_form( types[ 12 + combination % 2 ] );
			++combination;
		};
		for ( const auto& qualifiers : { plain, weak, non_coherent } )
		{
			for ( const auto level1 : level1_hints )
			{
				for ( const bool cache_hint : { false, true } )
				{
					const auto hints = std::string( level1 )
					    + ( cache_hint ? ".L2::cache_hint" : "" );
					for ( const bool prefetch : { false, true } )
					{
						if ( hints.empty() && !prefetch )
						{
							continue;
						}
						const auto hinted
						    = hints + ( prefetch ? ".L2::256B" : "" );
						sampled(
						    [ & ]( const scalar& t )
						    {
							    scalar_load( result,
							        spelling( "ld", "global",
							            qualifiers, hinted, t ),
							        t, 8, cache_hint );
						    } );
					}
					if ( qualifiers.after_space.empty() && !hints.empty() )
					{
						sampled(
						    [ & ]( const scalar& t )
						    {
							    scalar_store( result,
							        spelling( "st", "global",
							            qualifiers, hints, t ),
							        t, 8, cache_hint );
						    } );
					}
				}
			}
		}
		std::size_t sample = 0;
		for ( const auto& qualifiers : { plain, weak, non_coherent } )
		{
			for ( const auto level1 : level1_hints )
			{
				for ( const unsigned size : { 64u, 128u, 256u } )
				{
					for ( const bool cache_hint : { false, true } )
					{
						const auto hints = std::string( level1 )
						    + ( cache_hint ? ".L2::cache_hint" : "" )
						    + ".L2::" + std::to_string( size ) + "B";
						const auto target
						    = cache_hint || size == 256 ? 80u : 75u;
						// Scalar .L2::256B already exercises the CUDA wrappers.
						if ( size != 256 )
						{
							sampled(
							    [ & ]( const scalar& t )
							    {
								    scalar_load( result,
								        spelling( "ld", "global",
								            qualifiers, hints, t ),
								        t, 8, cache_hint )
								        .target = target;
							    } );
							wide_load( result,
							    spelling( "ld", "global", qualifiers,
							        hints, make_scalar( 'b', 128 ) ),
							    false, cache_hint );
							result.back().target = target;
						}
						prefetched_vectors( result, qualifiers, hints,
						    cache_hint, target, sample + size / 64 );
					}
				}
				++sample;
			}
		}
		window_matrix( result );
		parameter_loads( result );
		wide_forms( result );
		partial_vectors( result );
		literal_vectors( result );
		proxy_forms( result );
		priority_forms( result );
		ordered_forms( result );
		cache_operator_forms( result );
		for ( auto& batch : global_memory_batches( result ) )
		{
			append_batch( result, batch );
		}
		return result;
	}
}
