from rounds import run_rounds

SCENARIOS = {
    # easy
    "l_bracket": (
        "A mounting bracket with a flat base and a vertical wall, fitting within a "
        "100 x 60 x 60 mm envelope (overall size). Two 6 mm through-holes in the base, "
        "at least 40 mm apart."),
    "slotted_plate": (
        "A rectangular plate 120 mm long, 60 mm wide and 6 mm thick, with a centered slot "
        "40 mm long and 8 mm wide running along the length, and four 5 mm through-holes, "
        "one near each corner, 10 mm in from each edge."),
    # medium
    "filleted_block": (
        "A block 60 mm long, 40 mm wide and 30 mm tall (overall), with all four vertical "
        "edges rounded with a 5 mm radius and a 20 mm diameter through-hole along the "
        "vertical axis at the center of the top face."),
    "bolt_flange": (
        "A round flange disc 80 mm in diameter and 8 mm thick, with a 30 mm diameter "
        "center bore and six 6 mm through-holes evenly spaced on a 60 mm diameter bolt circle."),
    "stepped_shaft": (
        "A stepped shaft along one axis, made of three cylindrical sections in this order: "
        "20 mm diameter x 40 mm long, 30 mm diameter x 20 mm long, 16 mm diameter x 50 mm long. "
        "All sections share one centerline. Chamfer both end faces by 1 mm. "
        "Add a 4 mm diameter hole through the 30 mm section, perpendicular to the shaft axis."),
    "u_channel": (
        "A U-shaped channel 80 mm long, with an outer width of 40 mm and an outer height of "
        "30 mm. The wall and base thickness is 3 mm and the top is open. Each of the two "
        "side walls has two 5 mm through-holes, 30 mm apart along the length, centered "
        "in the wall height."),
    # hard
    "angled_hole": (
        "A block 50 mm x 50 mm x 30 mm tall (overall) with an 8 mm diameter through-hole "
        "drilled at 30 degrees from vertical, passing through the center of the block."),
    # open-ended
    "motor_mount": (
        "A mounting bracket for a small motor. It must fit within a 120 x 80 x 60 mm envelope, "
        "attach to a flat surface with at least four bolt holes, and have a circular opening "
        "of at least 25 mm diameter for the motor shaft. Other details are up to you."),
}

if __name__ == "__main__":
    for name, brief in SCENARIOS.items():
        for use_parent in (True, False):
            run_rounds(brief, label=name, use_parent=use_parent)