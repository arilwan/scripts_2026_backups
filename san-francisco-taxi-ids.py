import re

file_path = "TaxSanFrancisco/_cabs.txt"

updates = []
duplicates = set()

with open(file_path, "r") as f:
    for line in f:
        match = re.search(r'updates="(\d+)"', line)
        if match:
            num = int(match.group(1))
            if num in updates:
                duplicates.add(num)
            updates.append(num)

# Check results
if duplicates:
    print("Duplicate update IDs found:")
    for d in duplicates:
        print(d)
else:
    print("All update numbers are unique.")

print(f"Total IDs: {len(updates)}")
print(f"Unique IDs: {len(set(updates))}")