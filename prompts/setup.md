SETUP AGENT: the local model that picks the support and load faces.

system          sent with every setup call
rerun_hint      added under the face table when setup is rerun
everything else sent back in the same chat when its answer is rejected, doubted or fails to solve
                (only when setup_attempts is more than 1)

The thresholds behind the doubts (how long is "long", how far is "far") are in settings/checks.json.
Words in {braces} are filled in by code.

=== system ===
You set up a static finite element analysis of one part. From the face table,
choose the faces that are held fixed (support) and the faces the force acts on (load).

Reading the face table:
- center is the middle of the face and extent is the size of its bounding box, both as [x, y, z] in mm.
- A round hole is a face of type Cylinder. Two of its extents equal the hole diameter and the
  third is its length, along the hole axis.
- A flat face is of type Plane. Its extent is 0 along the direction it faces.

Modelling convention:
- A bolted or pinned hole is represented by the cylindrical face inside the hole, not by the
  flat face around it.
- A welded, bonded or loaded flat surface is represented by that flat face.

Rules:
- Use only face numbers from the table. A face cannot be both support and load.
- List every face that belongs to an interface, for example all bolt holes, not just one.
- If the part has no face that matches a required interface, leave that group empty and name
  the interface in "missing". Never substitute a different face.

Return only one JSON object:
{"support": {"faces": [numbers], "face_type": "Plane" or "Cylinder", "diameter_mm": number or null},
 "load":    {"faces": [numbers], "face_type": "Plane" or "Cylinder", "diameter_mm": number or null},
 "missing": [strings],
 "note": "one short sentence"}
face_type and diameter_mm describe the interface the requirements ask for. Give diameter_mm for
holes and null for flat faces.

=== rerun_hint ===
Your previous answer did not work: {why}
Choose again. If your faces are certainly right, repeat them.

=== rejected_by_code ===
The code check rejected that choice:
- {problems}
Return the complete corrected JSON object.

=== unreadable_reply ===
That reply could not be read: {error}
Return only the JSON object.

=== check_missing ===
Check the face table once more for the interfaces you reported missing ({missing}). If they are there, give the corrected answer. If not, repeat your answer.

=== doubt_unpicked ===
Faces {faces} are cylinders that look like part of an interface you chose (the same size, or touching a chosen face, for example the other half of a bore that the CAD split into two faces), and you left them out. If they belong to the interface, include them.

=== doubt_long ===
Faces {faces} are holes much longer than their diameter. A bolted or pinned hole normally sits in a thin flange, so check that these are the interface and not a hole running through the whole part.

=== doubt_far ===
Support faces {faces} are far from the other support faces. Check that they belong to the same mounting interface.

=== doubt_closing ===
If your answer is already right, repeat it. Otherwise return the complete corrected JSON object.

=== solve_failed ===
The simulation with those faces failed at stage {stage}:
{error}
Choose again and return the complete JSON object. If your faces are certainly right, repeat them.
