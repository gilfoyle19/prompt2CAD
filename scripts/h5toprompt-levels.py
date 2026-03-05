import glob
import h5py
import numpy as np
from geom_utils import *
import os
from deepcad_constants import *

###########
# Update this to the correct path
H5_VEC_FOLDER = 'deepcad_derived\\data\\cad_vec'  # Use backslashes for Windows
UNQUANTIZE = True
###########

def extract_h5_file(h5_file_path):
    """
    Takes in an h5 file path and returns a numpy array of the vectorized CAD command
    """
    with h5py.File(h5_file_path, "r") as h5_file:
        dataset_name = list(h5_file.keys())[0]
        data = h5_file[dataset_name][()]
    return data

def create_save_dir(vec_dir):
    """
    Sets up a directory called cadquery for saving generated prompt files.
    """
    root_data = os.path.dirname(vec_dir)
    cadquery_data = os.path.join(root_data, "prompts")
    os.makedirs(cadquery_data, exist_ok=True)
    
    logs_dir = os.path.join(root_data, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    if not os.path.exists(cadquery_data):
        raise OSError(f"Failed to create cadquery directory: {cadquery_data}")
    if not os.path.exists(logs_dir):
        raise OSError(f"Failed to create logs directory: {logs_dir}")
    return cadquery_data
    
def convert_h5_to_cadquery(vecs, save_prompt_dir):
    """
    Converts tokenized numpy array of CAD commands into natural language prompts at four levels (Abstract, Beginner, Intermediate, Expert) and generates keywords
    """
    def split_by_sketches(arr):
        split_indices = np.where(arr[:, 0] == EXTRUDE)[0] + 1
        split_arrays = np.split(arr, split_indices)[:-1]
        sketches = [arr[:-1] for arr in split_arrays]
        extrudes = [arr[-1:] for arr in split_arrays]
        return sketches, extrudes
    
    def split_by_loops(arr):
        split_indices = np.where(arr[:, 0] == SOL)[0]
        split_arrays = np.split(arr, split_indices)[1:]
        loops = [arr[1:] for arr in split_arrays]
        return loops
        
    def extract_extrude_params(extrusion_command, unquantize):
        extrude_theta = extrusion_command[0][6]
        extrude_phi = extrusion_command[0][7]
        extrude_gamma = extrusion_command[0][8]
        extrude_px = extrusion_command[0][9]
        extrude_py = extrusion_command[0][10]
        extrude_pz = extrusion_command[0][11]
        extrude_scale = extrusion_command[0][12]
        extrude_dir1 = extrusion_command[0][13]
        extrude_dir2 = extrusion_command[0][14]
        extrude_op = int(extrusion_command[0][15])
        extrude_type = int(extrusion_command[0][16])
        if unquantize:
            extrude_dir1 = extrude_dir1 / 256 * 2 - 1.0
            extrude_dir2 = extrude_dir2 / 256 * 2 - 1.0
            extrude_scale = extrude_scale / 256 * 2
        return extrude_theta, extrude_phi, extrude_gamma, extrude_px, extrude_py, extrude_pz, extrude_scale, extrude_dir1, extrude_dir2, extrude_op, extrude_type
    
    def describe_abstract(sketches, extrudes):
        shapes = []
        operations = []
        for i, sketch in enumerate(sketches):
            loops = split_by_loops(sketch)
            if not loops or all(len(loop) == 0 for loop in loops):
                shapes.append("empty")
                continue
            for loop in loops:
                for op in loop:
                    if op[0] == LINE:
                        shapes.append("rectangular" if len(loop) >= 4 else "linear")
                    elif op[0] == ARC:
                        shapes.append("curved")
                    elif op[0] == CIRCLE:
                        shapes.append("cylindrical")
            op_type = EXTRUDE_OPERATIONS[int(extrudes[i][0][15])]
            extent_type = EXTENT_TYPE[int(extrudes[i][0][16])]
            operation = "bidirectional hole" if op_type == "CutFeatureOperation" and extent_type == "TwoSidesFeatureExtentType" else \
                        "hole" if op_type == "CutFeatureOperation" else "block"
            operations.append(operation)
        shape_desc = " and ".join(set(shapes)) if shapes else "empty"
        op_desc = " with ".join(set(operations)) if operations else "no operations"
        return f"The model is a {shape_desc} shape {op_desc} features."

    def describe_beginner(sketches, extrudes, scale):
        desc = "The design involves creating a simple 3D shape. "
        for i, sketch in enumerate(sketches):
            loops = split_by_loops(sketch)
            if not loops or all(len(loop) == 0 for loop in loops):
                desc += f"Sketch {i} contains no valid shapes. "
                continue
            shapes = []
            dimensions = []
            radii = []
            for loop in loops:
                loop_shapes = []
                for op in loop:
                    if op[0] == LINE:
                        loop_shapes.append("rectangular" if len(loop) >= 4 else "linear")
                        x, y = op[1], op[2]
                        if UNQUANTIZE:
                            scale_factor = scale / (256 / 2 * NORM_FACTOR - 1)
                            translate = -(256 / 2)
                            x = (x + translate) * scale_factor
                            y = (y + translate) * scale_factor
                        dimensions.append((x, y))
                    elif op[0] == ARC:
                        loop_shapes.append("curved")
                        x, y = op[1], op[2]
                        if UNQUANTIZE:
                            scale_factor = scale / (256 / 2 * NORM_FACTOR - 1)
                            translate = -(256 / 2)
                            x = (x + translate) * scale_factor
                            y = (y + translate) * scale_factor
                        dimensions.append((x, y))
                    elif op[0] == CIRCLE:
                        loop_shapes.append("circle")
                        r = op[5]
                        if UNQUANTIZE:
                            scale_factor = scale / (256 / 2 * NORM_FACTOR - 1)
                            r = r * scale_factor
                        radii.append(r)
                shapes.extend(set(loop_shapes))
            op_type = EXTRUDE_OPERATIONS[int(extrudes[i][0][15])]
            extent_type = EXTENT_TYPE[int(extrudes[i][0][16])]
            dir1 = extrudes[i][0][13] / 256 * 2 - 1.0 if UNQUANTIZE else extrudes[i][0][13]
            dir2 = extrudes[i][0][14] / 256 * 2 - 1.0 if UNQUANTIZE else extrudes[i][0][14]
            shape_type = "block" if op_type in ["NewBodyFeatureOperation", "JoinFeatureOperation"] else "hole"
            shape_desc = " and ".join(set(shapes)) if shapes else "shape"
            if "circle" in shapes:
                max_radius = max(radii) if radii else 0
                desc += f"Sketch {i} includes a {shape_desc} with a radius of approximately {max_radius:.3f} units"
                if dimensions and ("rectangular" in shapes or "curved" in shapes):
                    max_x = max(abs(x) for x, _ in dimensions) if dimensions else 0
                    max_y = max(abs(y) for _, y in dimensions) if dimensions else 0
                    desc += f" and rectangular parts with length {max_x:.3f} units and width {max_y:.3f} units"
            else:
                max_x = max(abs(x) for x, _ in dimensions) if dimensions else 0
                max_y = max(abs(y) for _, y in dimensions) if dimensions else 0
                desc += f"Sketch {i} includes a {shape_desc} with approximate dimensions of length {max_x:.3f} units and width {max_y:.3f} units"
            if op_type == "CutFeatureOperation" and extent_type == "TwoSidesFeatureExtentType":
                desc += f", cut through in both directions with depths of {dir1:.3f} and {dir2:.3f} units. "
            else:
                desc += f", extruded to a height of {dir1:.3f} units to form a {shape_type}. "
        return desc.strip()

    def describe_intermediate(sketches, extrudes, scale):
        desc = "Create a 3D model by defining sketches and extruding them. "
        for i, sketch in enumerate(sketches):
            loops = split_by_loops(sketch)
            if not loops or all(len(loop) == 0 for loop in loops):
                desc += f"Sketch {i} contains no valid shapes and is skipped. "
                continue
            shapes = []
            dimensions = []
            radii = []
            for loop in loops:
                loop_shapes = []
                for op in loop:
                    if op[0] == LINE:
                        loop_shapes.append("rectangular" if len(loop) >= 4 else "linear")
                        x, y = op[1], op[2]
                        if UNQUANTIZE:
                            scale_factor = scale / (256 / 2 * NORM_FACTOR - 1)
                            translate = -(256 / 2)
                            x = (x + translate) * scale_factor
                            y = (y + translate) * scale_factor
                        dimensions.append((x, y))
                    elif op[0] == ARC:
                        loop_shapes.append("curved")
                        x, y = op[1], op[2]
                        if UNQUANTIZE:
                            scale_factor = scale / (256 / 2 * NORM_FACTOR - 1)
                            translate = -(256 / 2)
                            x = (x + translate) * scale_factor
                            y = (y + translate) * scale_factor
                        dimensions.append((x, y))
                    elif op[0] == CIRCLE:
                        loop_shapes.append("circle")
                        r = op[5]
                        if UNQUANTIZE:
                            scale_factor = scale / (256 / 2 * NORM_FACTOR - 1)
                            r = r * scale_factor
                        radii.append(r)
                shapes.extend(set(loop_shapes))
            shape_desc = " and ".join(set(shapes)) if shapes else "shape"
            desc += f"For sketch {i}, draw a two-dimensional {shape_desc} on a workplane. "
            if "circle" in shapes:
                max_radius = max(radii) if radii else 0
                desc += f"The {shape_desc} includes a circle with a radius of approximately {max_radius:.3f} units"
                if dimensions and ("rectangular" in shapes or "curved" in shapes):
                    max_x = max(abs((x + translate) * scale_factor) for x, _ in dimensions)
                    max_y = max(abs((y + translate) * scale_factor) for _, y in dimensions)
                    desc += f" and rectangular parts with a length of approximately {max_x:.3f} units and a width of approximately {max_y:.3f} units"
            elif dimensions:
                max_x = max(abs((x + translate) * scale_factor) for x, _ in dimensions)
                max_y = max(abs((y + translate) * scale_factor) for _, y in dimensions)
                desc += f"The {shape_desc} has a length of approximately {max_x:.3f} units and a width of approximately {max_y:.3f} units"
            desc += ". "
            op_type = EXTRUDE_OPERATIONS[int(extrudes[i][0][15])]
            extent_type = EXTENT_TYPE[int(extrudes[i][0][16])]
            dir1 = extrudes[i][0][13] / 256 * 2 - 1.0 if UNQUANTIZE else extrudes[i][0][13]
            dir2 = extrudes[i][0][14] / 256 * 2 - 1.0 if UNQUANTIZE else extrudes[i][0][14]
            action = "create a new solid" if op_type in ["NewBodyFeatureOperation", "JoinFeatureOperation"] else "cut from the existing solid"
            if op_type == "CutFeatureOperation" and extent_type == "TwoSidesFeatureExtentType":
                desc += f"Extrude the sketch by {dir1:.3f} units along the normal direction and {dir2:.3f} units in the opposite direction to {action}. "
            elif extent_type == "SymmetricFeatureExtentType":
                desc += f"Extrude the sketch symmetrically by {dir1:.3f} units in both directions along the normal to {action}. "
            else:
                desc += f"Extrude the sketch by {dir1:.3f} units along the normal direction to {action}. "
        return desc.strip()

    def describe_expert_workplane(sketch_plane_obj, sketch_num):
        return (
            f"For sketch {sketch_num}, create a CADQuery workplane with an origin at coordinates ({sketch_plane_obj.origin[0]}, {sketch_plane_obj.origin[1]}, {sketch_plane_obj.origin[2]}), "
            f"an X-axis direction vector of ({sketch_plane_obj.x_axis[0]}, {sketch_plane_obj.x_axis[1]}, {sketch_plane_obj.x_axis[2]}), "
            f"and a normal vector of ({sketch_plane_obj.normal[0]}, {sketch_plane_obj.normal[1]}, {sketch_plane_obj.normal[2]})."
        )
    
    def describe_expert_line(x, y, curr_x, curr_y, loop_list, unquantize, extrude_scale):
        if (x == curr_x) and (y == curr_y):
            return None
        if unquantize:
            scale = extrude_scale / (256 / 2 * NORM_FACTOR - 1)
            translate = -(256 / 2)
            x = (x + translate) * scale
            y = (y + translate) * scale
        if len(loop_list) == 0:
            return f"move to point ({x}, {y})"
        else:
            return f"draw a line to point ({x}, {y})"
        
    def describe_expert_arc(x, y, curr_x, curr_y, sweep, dir_flag, loop_list, unquantize, extrude_scale):
        arc_out = get_arc(x, y, curr_x, curr_y, sweep, dir_flag, is_numerical=True)
        if arc_out is None:
            return None
        start_point, mid_point, end_point = arc_out
        if unquantize:
            scale = extrude_scale / (256 / 2 * NORM_FACTOR - 1)
            translate = -(256 / 2)
            start_point_x = (start_point[0] + translate) * scale
            start_point_y = (start_point[1] + translate) * scale
            mid_point_x = (mid_point[0] + translate) * scale
            mid_point_y = (mid_point[1] + translate) * scale
            end_point_x = (end_point[0] + translate) * scale
            end_point_y = (end_point[1] + translate) * scale
            curr_x = (curr_x + translate) * scale
            curr_y = (curr_y + translate) * scale
        if len(loop_list) == 0:
            return f"move to ({curr_x}, {curr_y}) and draw a three-point arc through midpoint ({mid_point_x}, {mid_point_y}) to endpoint ({end_point_x}, {end_point_y})"
        else:
            return f"draw a three-point arc through midpoint ({mid_point_x}, {mid_point_y}) to endpoint ({end_point_x}, {end_point_y})"
        
    def describe_expert_circle(x, y, r, loop_list, unquantize, extrude_scale):
        if unquantize:
            scale = extrude_scale / (256 / 2 * NORM_FACTOR - 1)
            translate = -(256 / 2)
            x = (x + translate) * scale
            y = (y + translate) * scale
            r = r * scale
        if len(loop_list) == 0:
            return f"move to ({x}, {y}) and draw a circle with radius {r}"
        else:
            raise NotImplementedError("Circle with other operations in loop")
    
    def describe_expert_close_loop(loop_operations, loop_num, sketch_num):
        if not loop_operations or all(op is None for op in loop_operations):
            return None  # Skip empty loops
        valid_ops = [op for op in loop_operations if op is not None]
        if len(valid_ops) == 0:
            return None  # Skip loops with no valid operations
        if len(valid_ops) == 1 and "circle" in valid_ops[0].lower():
            return f"For loop {loop_num} in sketch {sketch_num}, create a closed shape by performing the following operation: {valid_ops[0]}."
        ops_desc = ", ".join(valid_ops[:-1]) + ", and " + valid_ops[-1] if len(valid_ops) > 1 else valid_ops[0]
        return f"For loop {loop_num} in sketch {sketch_num}, create a closed shape by performing the following operations in sequence: {ops_desc}, and then close the loop."

    def describe_expert_extrude(loops_joined, op, type, dir1, dir2, sketch_num, normal, repeat_sketch, repeat_loops):
        op_name = EXTRUDE_OPERATIONS[op]
        extent_type = EXTENT_TYPE[type]
        loop_refs = ", ".join([f"loop{l}" for l in loops_joined])
        
        if sketch_num == 0:
            if op_name in ["NewBodyFeatureOperation", "JoinFeatureOperation", "CutFeatureOperation", "IntersectFeatureOperation"]:
                if extent_type == "OneSideFeatureExtentType":
                    return f"For sketch {sketch_num}, extrude the shapes ({loop_refs}) by {dir1} units along the normal direction to create a new solid."
                elif extent_type == "SymmetricFeatureExtentType":
                    return f"For sketch {sketch_num}, extrude the shapes ({loop_refs}) symmetrically by {dir1} units in both directions along the normal to create a new solid."
                else:
                    if dir2 == 0:
                        return describe_expert_extrude(loops_joined, op, EXTENT_TYPE.index("OneSideFeatureExtentType"), dir1, dir2, sketch_num, normal, repeat_sketch, repeat_loops)
                    dir_with_normal = dir1
                    dir_against_normal = -dir2
                    return (
                        f"For sketch {sketch_num}, perform two extrusions for the shapes ({loop_refs}): first, extrude by {dir_with_normal} units along the normal direction; "
                        f"then, repeat the sketch and extrude by {dir_against_normal} units in the opposite direction. Combine both extrusions to form a single solid."
                    )
            else:
                raise NotImplementedError("First body not new body or join")
        else:
            if op_name in ["NewBodyFeatureOperation", "JoinFeatureOperation"]:
                if extent_type == "OneSideFeatureExtentType":
                    return f"For sketch {sketch_num}, extrude the shapes ({loop_refs}) by {dir1} units along the normal direction and union the result with the existing solid."
                elif extent_type == "SymmetricFeatureExtentType":
                    return f"For sketch {sketch_num}, extrude the shapes ({loop_refs}) symmetrically by {dir1} units in both directions along the normal and union the result with the existing solid."
                else:
                    if dir2 == 0:
                        return describe_expert_extrude(loops_joined, op, EXTENT_TYPE.index("OneSideFeatureExtentType"), dir1, dir2, sketch_num, normal, repeat_sketch, repeat_loops)
                    dir_with_normal = dir1
                    dir_against_normal = -dir2
                    return (
                        f"For sketch {sketch_num}, perform two extrusions for the shapes ({loop_refs}): first, extrude by {dir_with_normal} units along the normal direction; "
                        f"then, repeat the sketch and extrude by {dir_against_normal} units in the opposite direction. Union both extrusions with the existing solid."
                    )
            elif op_name == "CutFeatureOperation":
                if extent_type == "OneSideFeatureExtentType":
                    return f"For sketch {sketch_num}, extrude the shapes ({loop_refs}) by {dir1} units along the normal direction and cut the result from the existing solid."
                elif extent_type == "SymmetricFeatureExtentType":
                    return f"For sketch {sketch_num}, extrude the shapes ({loop_refs}) symmetrically by {dir1} units in both directions along the normal and cut the result from the existing solid."
                else:
                    dir_with_normal = dir1
                    dir_against_normal = -dir2
                    return (
                        f"For sketch {sketch_num}, perform two extrusions for the shapes ({loop_refs}): first, extrude by {dir_with_normal} units along the normal direction; "
                        f"then, repeat the sketch and extrude by {dir_against_normal} units in the opposite direction. Cut both extrusions from the existing solid."
                    )
            else:
                if extent_type == "OneSideFeatureExtentType":
                    return f"For sketch {sketch_num}, extrude the shapes ({loop_refs}) by {dir1} units along the normal direction and intersect the result with the existing solid."
                elif extent_type == "SymmetricFeatureExtentType":
                    return f"For sketch {sketch_num}, extrude the shapes ({loop_refs}) symmetrically by {dir1} units in both directions along the normal and intersect the result with the existing solid."
                else:
                    dir_with_normal = dir1
                    dir_against_normal = -dir2
                    return (
                        f"For sketch {sketch_num}, perform two extrusions for the shapes ({loop_refs}): first, extrude by {dir_with_normal} units along the normal direction; "
                        f"then, repeat the sketch and extrude by {dir_against_normal} units in the opposite direction. Intersect both extrusions with the existing solid."
                    )

    def generate_keywords(sketches, extrudes):
        keywords = []
        for sketch in sketches:
            loops = split_by_loops(sketch)
            if not loops or all(len(loop) == 0 for loop in loops):
                keywords.append("empty loop")
                continue
            for loop in loops:
                for op in loop:
                    if op[0] == LINE:
                        keywords.append("rectangular" if len(loop) >= 4 else "linear")
                    elif op[0] == ARC:
                        keywords.append("curved")
                    elif op[0] == CIRCLE:
                        keywords.append("cylindrical")
        for extrude in extrudes:
            op_type = EXTRUDE_OPERATIONS[int(extrude[0][15])]
            extent_type = EXTENT_TYPE[int(extrude[0][16])]
            if op_type == "CutFeatureOperation":
                if extent_type == "TwoSidesFeatureExtentType":
                    keywords.append("bidirectional hole")
                else:
                    keywords.append("hole")
            elif op_type in ["NewBodyFeatureOperation", "JoinFeatureOperation"]:
                keywords.append("block")
            keywords.append("extrude")
        return sorted(list(set(keywords)))

    def join_loops(loops, sketch_num):
        return list(range(len(loops)))

    prompt = (
        "Generate a CADQuery Python script with accurate workplanes, sketches and operations based on the following instructions."
    )
    
    sketches, extrudes = split_by_sketches(vecs)
    total_loop_count = 0
    curr_x = 128
    curr_y = 128
    skipped_loops = []
    
    # Generate prompts
    abstract_prompt = describe_abstract(sketches, extrudes)
    beginner_prompt = describe_beginner(sketches, extrudes, extrudes[0][0][12] if extrudes else 1.0)
    intermediate_prompt = describe_intermediate(sketches, extrudes, extrudes[0][0][12] if extrudes else 1.0)
    expert_prompt = prompt
    
    for i, sketch in enumerate(sketches):
        extrude = extrudes[i]
        theta, phi, gamma, px, py, pz, scale, dir1, dir2, op, type = extract_extrude_params(extrude, UNQUANTIZE)
        
        if dir1 == 0:
            print(f"WARNING: Sketch {i} has zero extrusion (dir1=0), skipping.")
            continue
        if dir2 == 0 and type == EXTENT_TYPE.index("TwoSidesFeatureExtentType"):
            print(f"WARNING: Sketch {i} has two-sided extrude with no second extrude value, skipping.")
            continue
        
        sketch_plane = CoordSystem(np.array([px, py, pz]), theta, phi, gamma)
        sketch_plane.denumericalize(256)
        expert_prompt += f" {describe_expert_workplane(sketch_plane, i)}"
        
        loops = split_by_loops(sketch)
        loops_in_this_sketch = []
        loop_chunk = ""
        
        for loop in loops:
            loop_ops = []
            for s_ind, sketch_op in enumerate(loop):
                if sketch_op[0] == LINE:
                    point_x = sketch_op[1]
                    point_y = sketch_op[2]
                    line_desc = describe_expert_line(point_x, point_y, curr_x, curr_y, loop_ops, UNQUANTIZE, scale)
                    if line_desc:
                        loop_ops.append(line_desc)
                    curr_x = point_x
                    curr_y = point_y
                elif sketch_op[0] == ARC:
                    end_x = sketch_op[1]
                    end_y = sketch_op[2]
                    sweep_angle = sketch_op[3]
                    directional_flag = sketch_op[4]
                    arc_desc = describe_expert_arc(end_x, end_y, curr_x, curr_y, sweep_angle, directional_flag, loop_ops, UNQUANTIZE, scale)
                    if arc_desc:
                        loop_ops.append(arc_desc)
                    curr_x = end_x
                    curr_y = end_y
                elif sketch_op[0] == CIRCLE:
                    center_x = sketch_op[1]
                    center_y = sketch_op[2]
                    circle_radius = sketch_op[5]
                    circle_desc = describe_expert_circle(center_x, center_y, circle_radius, loop_ops, UNQUANTIZE, scale)
                    loop_ops.append(circle_desc)
                else:
                    print(f"WARNING: Unsupported operation {sketch_op[0]} in sketch {i}, loop {total_loop_count}")
                    continue
            
            loop_desc = describe_expert_close_loop(loop_ops, total_loop_count, i)
            if loop_desc is None:
                print(f"WARNING: Empty or invalid loop {total_loop_count} in sketch {i}, skipping.")
                skipped_loops.append(f"loop {total_loop_count} in sketch {i}")
                total_loop_count += 1
                continue
            expert_prompt += f" {loop_desc}"
            loop_chunk += loop_desc + "\n"
            loops_in_this_sketch.append(total_loop_count)
            total_loop_count += 1
        
        if not loops_in_this_sketch:
            print(f"WARNING: Sketch {i} has no valid loops, skipping extrusion.")
            continue
        loops_joined = join_loops(loops_in_this_sketch, i)
        extrude_desc = describe_expert_extrude(loops_joined, op, type, dir1, dir2, i, sketch_plane.normal, describe_expert_workplane(sketch_plane, i), loop_chunk)
        expert_prompt += f" {extrude_desc}"
    
    if not expert_prompt.strip() == prompt.strip():
        expert_prompt += "."  # Add final period for the paragraph
    else:
        raise ValueError("No valid sketches or loops to generate prompts, check .h5 file data.")
    
    keywords = generate_keywords(sketches, extrudes)
    
    # Combine all prompts and keywords
    final_prompt = (
        f"Abstract Prompt:\n{abstract_prompt}\n\n"
        f"Beginner Prompt:\n{beginner_prompt}\n\n"
        f"Intermediate Prompt:\n{intermediate_prompt}\n\n"
        f"Expert Prompt:\n{expert_prompt}\n\n"
        f"Keywords:\n{', '.join(keywords)}"
    )
    
    try:
        os.makedirs(os.path.dirname(save_prompt_dir), exist_ok=True)
        print(f"Attempting to save prompt to: {save_prompt_dir}")
        with open(save_prompt_dir, "w", encoding="utf-8") as file:
            file.write(final_prompt)
        print(f"Successfully saved prompt to: {save_prompt_dir}")
    except OSError as e:
        raise OSError(f"Failed to save prompt to {save_prompt_dir}: {e}")
    
    return

if __name__ == "__main__":
    print(f"Checking H5_VEC_FOLDER: {os.path.abspath(H5_VEC_FOLDER)}")
    print(f"Directory exists: {os.path.exists(H5_VEC_FOLDER)}")
    
    try:
        root_save_dir = create_save_dir(H5_VEC_FOLDER)
    except OSError as e:
        print(f"ERROR: Failed to create save directory: {e}")
        exit(1)
    
    prefix = os.path.dirname(H5_VEC_FOLDER)
    
    code_files_not_generated = 0
    code_files_successfully_generated = 0
    no_code = []
    file_difference_from_deepcad = []
    
    print(f"Searching for .h5 files in: {H5_VEC_FOLDER}")
    h5_files = glob.glob(os.path.join(H5_VEC_FOLDER, "**", "*.h5"), recursive=True)
    
    if not h5_files:
        print("No .h5 files found. Please check H5_VEC_FOLDER path or directory structure.")
        exit(1)
    
    for i, h5_vec_path in enumerate(h5_files):
        print(f"Num: {i}")
        print(f"Path: {h5_vec_path}")
        
        relative_path = os.path.relpath(h5_vec_path, H5_VEC_FOLDER)
        prompt_file_save_path = os.path.join(root_save_dir, os.path.splitext(relative_path)[0] + ".txt")
        
        h5_vec = extract_h5_file(h5_vec_path)
        
        try:
            convert_h5_to_cadquery(h5_vec, prompt_file_save_path)
            code_files_successfully_generated += 1
        except (TypeError, ValueError, OSError) as e:
            print(f"ERROR: {h5_vec_path} NO GENERATION: {e}")
            code_files_not_generated += 1
            no_code.append(os.path.splitext(relative_path)[0])
            stl_path = os.path.join(prefix, "deepcad_stl", os.path.splitext(relative_path)[0] + ".stl")
            if os.path.exists(stl_path):
                file_difference_from_deepcad.append(f"prompt: {os.path.splitext(relative_path)[0]}")
    
    print(f"Total number of h5_vec files: {len(h5_files)}")
    print(f"Successful prompt file generations: {code_files_successfully_generated}")
    print(f"Prompt file fails: {code_files_not_generated}")
    
    try:
        with open(os.path.join(prefix, "logs", "prompt_issues.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(no_code))
        with open(os.path.join(prefix, "logs", "log_files.txt"), "w", encoding="utf-8") as f:
            f.write("\n".join(file_difference_from_deepcad))
    except OSError as e:
        print(f"ERROR: Failed to write log files: {e}")