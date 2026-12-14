#include "target.hh"

namespace kerneldec::ptx
{
	namespace
	{
		constexpr target targets[] = {
		    { "sm_10", { 1, 0 }, 10, {} },
		    { "sm_11", { 1, 0 }, 11, {} },
		    { "sm_12", { 1, 2 }, 12, {} },
		    { "sm_13", { 1, 2 }, 13, {} },
		    { "sm_20", { 2, 0 }, 20, {} },
		    { "sm_30", { 3, 0 }, 30, {} },
		    { "sm_35", { 3, 1 }, 35, {} },
		    { "sm_32", { 4, 0 }, 32, {} },
		    { "sm_50", { 4, 0 }, 50, {} },
		    { "sm_37", { 4, 1 }, 37, {} },
		    { "sm_52", { 4, 1 }, 52, {} },
		    { "sm_53", { 4, 2 }, 53, {} },
		    { "sm_60", { 5, 0 }, 60, {} },
		    { "sm_61", { 5, 0 }, 61, {} },
		    { "sm_62", { 5, 0 }, 62, {} },
		    { "sm_70", { 6, 0 }, 70, {} },
		    { "sm_72", { 6, 1 }, 72, {} },
		    { "sm_75", { 6, 3 }, 75, {} },
		    { "sm_80", { 7, 0 }, 80, {} },
		    { "sm_86", { 7, 1 }, 86, {} },
		    { "sm_87", { 7, 4 }, 87, {} },
		    { "sm_89", { 7, 8 }, 89, {} },
		    { "sm_90", { 7, 8 }, 90, {} },
		    { "sm_90a", { 8, 0 }, 90, {} },
		    { "sm_100", { 8, 6 }, 100, {} },
		    { "sm_100a", { 8, 6 }, 100, {} },
		    { "sm_101", { 8, 6 }, 101, "sm_110" },
		    { "sm_101a", { 8, 6 }, 101, "sm_110a" },
		    { "sm_120", { 8, 7 }, 120, {} },
		    { "sm_120a", { 8, 7 }, 120, {} },
		    { "sm_100f", { 8, 8 }, 100, {} },
		    { "sm_101f", { 8, 8 }, 101, "sm_110f" },
		    { "sm_103", { 8, 8 }, 103, {} },
		    { "sm_103a", { 8, 8 }, 103, {} },
		    { "sm_103f", { 8, 8 }, 103, {} },
		    { "sm_120f", { 8, 8 }, 120, {} },
		    { "sm_121", { 8, 8 }, 121, {} },
		    { "sm_121a", { 8, 8 }, 121, {} },
		    { "sm_121f", { 8, 8 }, 121, {} },
		    { "sm_88", { 9, 0 }, 88, {} },
		    { "sm_110", { 9, 0 }, 110, {} },
		    { "sm_110a", { 9, 0 }, 110, {} },
		    { "sm_110f", { 9, 0 }, 110, {} },
		    { "sm_107", { 9, 4 }, 107, {} },
		    { "sm_107a", { 9, 4 }, 107, {} },
		    { "sm_107f", { 9, 4 }, 107, {} },
		};
	}

	const target* find_target( std::string_view name ) noexcept
	{
		if ( name.starts_with( "compute_" ) )
		{
			name.remove_prefix( 8 );
		}
		else if ( name.starts_with( "sm_" ) )
		{
			name.remove_prefix( 3 );
		}
		else
		{
			return nullptr;
		}

		for ( const auto& candidate : targets )
		{
			if ( candidate.name.substr( 3 ) == name )
			{
				return &candidate;
			}
		}
		return nullptr;
	}

	namespace
	{
		// PTX ISA "Architecture Families": sm_101 belongs to the sm_11x family (renamed sm_110).
		unsigned family_of( unsigned architecture ) noexcept
		{
			return architecture == 101 ? 11 : architecture / 10;
		}
	}

	bool provides_target_features(
	    std::string_view name, std::span<const std::string_view> required ) noexcept
	{
		if ( required.empty() )
		{
			return true;
		}
		const auto* selected = find_target( name );
		if ( !selected )
		{
			return false;
		}
		const auto variant = selected->name.back();
		for ( const auto requirement : required )
		{
			const auto* wanted = find_target( requirement );
			if ( wanted->name.back() == 'a' )
			{
				if ( wanted == selected )
				{
					return true;
				}
			}
			else if ( ( variant == 'a' || variant == 'f' )
			    && family_of( selected->architecture )
			        == family_of( wanted->architecture )
			    && selected->architecture >= wanted->architecture )
			{
				return true;
			}
		}
		return false;
	}

	std::string target_list( std::span<const std::string_view> targets )
	{
		std::string result;
		for ( std::size_t index = 0; index < targets.size(); ++index )
		{
			if ( index != 0 )
			{
				result += index + 1 == targets.size() ? " or " : ", ";
			}
			result += targets[ index ];
		}
		return result;
	}
}
