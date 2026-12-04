"""Shared constants and helpers used by the pipeline scripts and the Streamlit app."""

SCOPED_PAGES = ["Homepage", "Press releases", "Radio", "Product of USA",
                "Loans and grants", "Veterans"]
BENCHMARK_PAGE = "Disaster Resource Center"

US_TERRITORIES = {"Puerto Rico", "U.S. Virgin Islands", "Guam", "American Samoa",
                  "Northern Mariana Islands"}

REGIONS = {
    "Canada": "Canada & Europe", "United Kingdom": "Canada & Europe", "Germany": "Canada & Europe",
    "Ireland": "Canada & Europe", "Romania": "Canada & Europe", "Spain": "Canada & Europe",
    "Netherlands": "Canada & Europe", "France": "Canada & Europe", "Italy": "Canada & Europe",
    "Sweden": "Canada & Europe", "Portugal": "Canada & Europe", "Poland": "Canada & Europe",
    "Ukraine": "Canada & Europe", "Greece": "Canada & Europe", "Belgium": "Canada & Europe",
    "Switzerland": "Canada & Europe", "Denmark": "Canada & Europe", "Czechia": "Canada & Europe",
    "Estonia": "Canada & Europe", "Austria": "Canada & Europe", "Hungary": "Canada & Europe",
    "Norway": "Canada & Europe", "Finland": "Canada & Europe", "Lithuania": "Canada & Europe",
    "Slovakia": "Canada & Europe", "Bulgaria": "Canada & Europe", "Russia": "Canada & Europe",
    "Latvia": "Canada & Europe", "Croatia": "Canada & Europe", "Serbia": "Canada & Europe",
    "Slovenia": "Canada & Europe", "Iceland": "Canada & Europe", "Luxembourg": "Canada & Europe",
    "Belarus": "Canada & Europe", "Moldova": "Canada & Europe",
    "China": "Asia-Pacific", "India": "Asia-Pacific", "Japan": "Asia-Pacific", "Vietnam": "Asia-Pacific",
    "Indonesia": "Asia-Pacific", "Hong Kong": "Asia-Pacific", "South Korea": "Asia-Pacific",
    "Singapore": "Asia-Pacific", "Australia": "Asia-Pacific", "Philippines": "Asia-Pacific",
    "New Zealand": "Asia-Pacific", "Taiwan": "Asia-Pacific", "Thailand": "Asia-Pacific",
    "Pakistan": "Asia-Pacific", "Malaysia": "Asia-Pacific", "Bangladesh": "Asia-Pacific",
    "Sri Lanka": "Asia-Pacific", "Nepal": "Asia-Pacific", "Cambodia": "Asia-Pacific",
    "Mongolia": "Asia-Pacific", "Kazakhstan": "Asia-Pacific", "Uzbekistan": "Asia-Pacific",
    "Brazil": "Latin America", "Mexico": "Latin America", "Argentina": "Latin America",
    "Colombia": "Latin America", "Peru": "Latin America", "Chile": "Latin America",
    "Ecuador": "Latin America", "Guatemala": "Latin America", "Uruguay": "Latin America",
    "Dominican Republic": "Latin America", "Costa Rica": "Latin America", "Venezuela": "Latin America",
    "Bolivia": "Latin America", "Paraguay": "Latin America", "Honduras": "Latin America",
    "El Salvador": "Latin America", "Panama": "Latin America", "Nicaragua": "Latin America",
    "Jamaica": "Latin America", "Cuba": "Latin America", "Trinidad & Tobago": "Latin America",
    "Haiti": "Latin America",
}
REGION_ORDER = ["United States", "U.S. territories", "Canada & Europe", "Asia-Pacific",
                "Latin America", "Middle East & Africa / other"]


def region_of(country: str) -> str:
    if country == "United States":
        return "United States"
    if country in US_TERRITORIES:
        return "U.S. territories"
    if country.startswith("T") and "rkiye" in country:  # encoding variants of Türkiye
        return "Canada & Europe"
    return REGIONS.get(country, "Middle East & Africa / other")


SEASON = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
          6: "Summer", 7: "Summer", 8: "Summer", 9: "Fall", 10: "Fall", 11: "Fall"}
