import pandas as pd
import numpy as np
from datetime import datetime
import openpyxl

# Read the two Excel files
print("Reading files...")
df1 = pd.read_excel('Metadata/DB_DETERMINER_Osteopor_Ospeopen_Healthy.xlsx')
df2 = pd.read_excel('Metadata/scheda determiner (Risposte).xlsx')

print(f"Dataset 1 shape: {df1.shape}")
print(f"Dataset 2 shape: {df2.shape}")

# Calculate age from Dataset 2
print("\nCalculating ages from Dataset 2...")
df2['data di nascita'] = pd.to_datetime(df2['data di nascita'], errors='coerce')
df2['data compilazione'] = pd.to_datetime(df2['data compilazione'], errors='coerce')

# Calculate age in years
df2['calculated_age'] = (df2['data compilazione'] - df2['data di nascita']).dt.days / 365.25

# Remove rows with missing age calculation
df2_with_age = df2.dropna(subset=['calculated_age']).copy()
print(f"Dataset 2 with valid ages: {len(df2_with_age)} rows")

# Create age-to-ID mapping from Dataset 1
print("\nCreating age-to-ID mapping...")
age_to_id = {}
for idx, row in df1.iterrows():
    age = row['Age']
    id_val = row['ID']
    if pd.notna(age) and pd.notna(id_val):
        if age not in age_to_id:
            age_to_id[age] = []
        age_to_id[age].append(id_val)

print(f"Created mapping for {len(age_to_id)} unique ages from Dataset 1")

# Get all IDs from Dataset 1 for tracking
all_ids_dataset1 = [id for id in df1['ID'].unique() if pd.notna(id)]
print(f"Total unique IDs in Dataset 1: {len(all_ids_dataset1)}")

# Adaptive tolerance matching
print("\n" + "="*60)
print("ADAPTIVE TOLERANCE MATCHING")
print("="*60)

initial_tolerance = 0.01  # Start with 0.01 years (~3.65 days)
max_tolerance = 0.1       # Maximum tolerance to try
tolerance_step = 0.01     # Increment step

# Initialize match tracking - key is nome, value is match info
# This ensures we only record the first (lowest) tolerance that worked
matched_records = {}

tolerance = initial_tolerance
iteration = 1
final_tolerance = tolerance

while tolerance <= max_tolerance:
    print(f"\n--- Iteration {iteration}: Tolerance = {tolerance:.3f} years ({tolerance * 365.25:.1f} days) ---")
    
    new_matches_this_round = 0
    
    # Try to match each record in Dataset 2 that hasn't been matched yet
    for idx, row2 in df2_with_age.iterrows():
        nome = row2['nome e cognome (iniziali per anonimato)']
        
        # Skip if already matched in previous iteration
        if nome in matched_records:
            continue
            
        age2 = row2['calculated_age']
        best_match_id = None
        best_diff = float('inf')
        
        # Find closest matching age within current tolerance
        for age1, ids in age_to_id.items():
            diff = abs(age1 - age2)
            if diff < tolerance and diff < best_diff:
                best_diff = diff
                best_match_id = ids[0]  # Take first ID if multiple rows
        
        # If found a match, record it with the current tolerance
        if best_match_id is not None:
            matched_records[nome] = {
                'nome': nome,
                'matched_id': best_match_id,
                'calculated_age': age2,
                'age_difference': best_diff,
                'tolerance_used': tolerance
            }
            new_matches_this_round += 1
    
    # Calculate matching statistics
    matched_ids_list = [m['matched_id'] for m in matched_records.values()]
    unique_matched_ids = set(matched_ids_list)
    unmatched_ids_dataset1 = set(all_ids_dataset1) - unique_matched_ids
    
    records_matched_dataset2 = len(matched_records)
    records_unmatched_dataset2 = len(df2_with_age) - records_matched_dataset2
    ids_matched_dataset1 = len(unique_matched_ids)
    ids_unmatched_dataset1 = len(unmatched_ids_dataset1)
    
    print(f"  New matches this round: {new_matches_this_round}")
    print(f"  Total Dataset 2 records matched so far: {records_matched_dataset2}/{len(df2_with_age)}")
    print(f"  Total Dataset 1 IDs matched so far: {ids_matched_dataset1}/{len(all_ids_dataset1)}")
    print(f"  Unmatched IDs from Dataset 1: {ids_unmatched_dataset1}")
    
    # Save current tolerance as final
    final_tolerance = tolerance
    
    # Check if we should continue
    if ids_unmatched_dataset1 == 0:
        print(f"\n✅ SUCCESS! All IDs from Dataset 1 matched at tolerance = {tolerance:.3f} years")
        break
    elif tolerance >= max_tolerance:
        print(f"\n⚠️  Reached maximum tolerance ({max_tolerance:.3f} years)")
        print(f"  {ids_unmatched_dataset1} IDs from Dataset 1 remain unmatched")
        break
    else:
        # Increase tolerance for next iteration
        tolerance = round(tolerance + tolerance_step, 3)
        iteration += 1

# Convert matched_records to list and add unmatched records
best_matches = list(matched_records.values())

# Add unmatched records from Dataset 2
for idx, row2 in df2_with_age.iterrows():
    nome = row2['nome e cognome (iniziali per anonimato)']
    if nome not in matched_records:
        best_matches.append({
            'nome': nome,
            'matched_id': None,
            'calculated_age': row2['calculated_age'],
            'age_difference': None,
            'tolerance_used': None
        })

print("\n" + "="*60)
print(f"FINAL TOLERANCE: {final_tolerance:.3f} years ({final_tolerance * 365.25:.1f} days)")
print("="*60)

# Create matches DataFrame
matches_df = pd.DataFrame(best_matches)
print(f"\nTotal matches found: {matches_df['matched_id'].notna().sum()}")

# Add ID column to Dataset 2
print("\n=== Adding ID column to Dataset 2 ===")
df2_with_id = df2.copy()
df2_with_id.insert(0, 'ID', None)

# Map the matched IDs back to df2
for idx, match in enumerate(best_matches):
    nome = match['nome']
    matched_id = match['matched_id']
    if matched_id is not None:
        # Find the row in df2_with_id with this name and set the ID
        mask = df2_with_id['nome e cognome (iniziali per anonimato)'] == nome
        df2_with_id.loc[mask, 'ID'] = matched_id

# Calculate final statistics
matched_ids_set = set([m['matched_id'] for m in best_matches if m['matched_id'] is not None])
unmatched_ids = set(all_ids_dataset1) - matched_ids_set

print(f"Dataset 2 records with ID: {df2_with_id['ID'].notna().sum()}")
print(f"Dataset 2 records without ID: {df2_with_id['ID'].isna().sum()}")

# Show detailed unmatched IDs from Dataset 1
print("\n" + "="*60)
print("UNMATCHED IDs FROM DATASET 1")
print("="*60)
print(f"Total unique IDs in Dataset 1: {len(all_ids_dataset1)}")
print(f"IDs successfully matched: {len(matched_ids_set)}")
print(f"IDs NOT matched: {len(unmatched_ids)}")

if len(unmatched_ids) > 0:
    print("\n⚠️  UNMATCHED IDs:")
    unmatched_details = []
    for unmatched_id in sorted(unmatched_ids):
        id_rows = df1[df1['ID'] == unmatched_id]
        if len(id_rows) > 0:
            age = id_rows.iloc[0]['Age']
            state = id_rows.iloc[0].get('State', 'N/A')
            unmatched_details.append({
                'ID': unmatched_id,
                'Age': age,
                'State': state
            })
    
    unmatched_df = pd.DataFrame(unmatched_details)
    print(unmatched_df.to_string(index=False))
else:
    print("\n✅ All IDs from Dataset 1 were successfully matched!")

# Verification sample
print("\n" + "="*60)
print("VERIFICATION (Sample of 5 matches)")
print("="*60)
verification_sample = []
for idx, row2 in df2_with_id.dropna(subset=['ID']).head(5).iterrows():
    matched_id = row2['ID']
    age2 = row2['calculated_age']
    age1_rows = df1[df1['ID'] == matched_id]
    if len(age1_rows) > 0:
        age1 = age1_rows.iloc[0]['Age']
        verification_sample.append({
            'ID': matched_id,
            'Nome': row2['nome e cognome (iniziali per anonimato)'],
            'Age_Dataset1': f"{age1:.4f}",
            'Age_Dataset2': f"{age2:.4f}",
            'Difference': f"{abs(age1 - age2):.4f}"
        })

verification_df = pd.DataFrame(verification_sample)
print(verification_df.to_string(index=False))

# Save all output files
print("\n" + "="*60)
print("SAVING OUTPUT FILES")
print("="*60)

# Save Dataset 1 as-is
df1.to_excel('Metadata/dataset1_with_id.xlsx', index=False)
df1.to_csv('Metadata/dataset1_with_id.csv', index=False)
print("✓ Saved Metadata/dataset1_with_id.xlsx and .csv")

# Save Dataset 2 with ID column
df2_with_id.to_excel('Metadata/dataset2_with_id.xlsx', index=False)
df2_with_id.to_csv('Metadata/dataset2_with_id.csv', index=False)
print("✓ Saved Metadata/dataset2_with_id.xlsx and .csv")

# Save matching reference with tolerance info
# Don't add final_tolerance_years column since each row has its own tolerance_used
matches_df.to_excel('Metadata/id_matching_reference.xlsx', index=False)
matches_df.to_csv('Metadata/id_matching_reference.csv', index=False)
print("✓ Saved Metadata/id_matching_reference.xlsx and .csv")

# Create a tolerance distribution summary
tolerance_distribution = matches_df[matches_df['tolerance_used'].notna()]['tolerance_used'].value_counts().sort_index()
print("\n  Tolerance distribution:")
for tol, count in tolerance_distribution.items():
    print(f"    {tol:.3f} years: {count} matches")

# Save matching summary
matching_summary = pd.DataFrame([{
    'final_tolerance_years': final_tolerance,
    'final_tolerance_days': final_tolerance * 365.25,
    'total_records_dataset2': len(df2_with_id),
    'matched_records_dataset2': df2_with_id['ID'].notna().sum(),
    'unmatched_records_dataset2': df2_with_id['ID'].isna().sum(),
    'total_ids_dataset1': len(all_ids_dataset1),
    'matched_ids_dataset1': len(matched_ids_set),
    'unmatched_ids_dataset1': len(unmatched_ids)
}])
matching_summary.to_excel('Metadata/matching_summary.xlsx', index=False)
matching_summary.to_csv('Metadata/matching_summary.csv', index=False)
print("✓ Saved Metadata/matching_summary.xlsx and .csv")

# Save unmatched IDs if any
if len(unmatched_ids) > 0:
    unmatched_df.to_excel('Metadata/unmatched_ids_dataset1.xlsx', index=False)
    unmatched_df.to_csv('Metadata/unmatched_ids_dataset1.csv', index=False)
    print("✓ Saved Metadata/unmatched_ids_dataset1.xlsx and .csv")

print("\n" + "="*60)
print("✅ ALL FILES SAVED SUCCESSFULLY!")
print("="*60)
print(f"\n📊 FINAL STATISTICS:")
print(f"   Final tolerance: {final_tolerance:.3f} years ({final_tolerance * 365.25:.1f} days)")
print(f"   Dataset 1: {len(matched_ids_set)}/{len(all_ids_dataset1)} IDs matched")
print(f"   Dataset 2: {df2_with_id['ID'].notna().sum()}/{len(df2_with_id)} records matched")
print("\nOutput files in Metadata/:")
print("  1. dataset1_with_id.xlsx / .csv")
print("  2. dataset2_with_id.xlsx / .csv")
print("  3. id_matching_reference.xlsx / .csv (includes tolerance_used per match)")
print("  4. matching_summary.xlsx / .csv (overall statistics)")
if len(unmatched_ids) > 0:
    print("  5. unmatched_ids_dataset1.xlsx / .csv")