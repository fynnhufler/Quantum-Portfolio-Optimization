import json

# Load the data from input.json
with open('input.json') as file:
    data = json.load(file)

# Initialize sets to store unique industries and sectors
industries = set()
sectors = set()

# Iterate over all assets
for asset in data['data']['assets'].values():
    industries.add(asset.get('industry', 'Unknown'))
    sectors.add(asset.get('sector', 'Unknown'))

# Output the unique industries and sectors
print("Unique Industries:", industries)
print("There are ", len(industries), " industries")
print("Unique Sectors:", sectors)
print("There are ", len(sectors), " sectors")