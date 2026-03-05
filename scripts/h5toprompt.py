"""
Script to convert DeepCAD tokenized numpy arrays into natural language prompts for generating CADQuery Python scripts.
This script reads h5 files containing vectorized CAD commands, processes them to create a natural language description of the CAD operations, and saves the descriptions as text files.
"""

import glob
import h5py
import numpy as np
from geom_utils import *
import os
from deepcad_constants import *

###########
# May need to update this if your data is stored elsewhere
H5_VEC_FOLDER = 'deepcad_derived/data/cad_vec'
UNQUANTIZE = True
###########

def extract_h5_file(h5_file_path):
    """
    Takes in an h5 file path and returns a numpy array of the vectorized CAD command

    Args:
        h5_file_path (str): path to h5 file (.h5)

    Returns:
        data (numpyarray): of the CAD command sequence, per DeepCAD tokenization
    """
    with h5py.File(h5_file_path, "r") as h5_file:
        dataset_name = list(h5_file.keys())[0]  # Get the first dataset
        data = h5_file[dataset_name][()]  # Read dataset into memory
    return data

def create_save_dir(vec_dir):
    """
    Sets up a directory called cadquery for saving generated prompt files. It will create it one level up from the H5_VEC_FOLDER.

    Args:
        vec_dir (str): path to h5 vecs/ folder

    Returns:
        cadquery_data (str): returns path to newly generated cadquery/ directory
    """
    root_data = vec_dir.rsplit("/", 1)[0]
    cadquery_data = root_data + "/cadquery"
    if not os.path.exists(cadquery_data):
        os.makedirs(cadquery_data) 
        
    # Also create a logsdir
    if not os.path.exists(root_data + "/logs"):
        os.makedirs(root_data + "/logs")
    return cadquery_data
    
def convert_h5_to_cadquery(vecs, save_prompt_dir):
    """
    Master function that converts tokenized numpy array of CAD commands into a natural language prompt for generating a CADQuery Python script

    Args:
        vecs (numpyarray): array containing the CAD commands
        save_prompt_dir (str): full path to where the .txt file with the prompt should be saved

    Returns:
        None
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
    
    def describe_workplane(sketch_plane_obj, sketch_num):
        return (
            f"For sketch {sketch_num}, create a CADQuery workplane with the following properties:\n"
            f"- Origin at coordinates ({sketch_plane_obj.origin[0]}, {sketch_plane_obj.origin[1]}, {sketch_plane_obj.origin[2]})\n"
            f"- X-axis direction vector ({sketch_plane_obj.x_axis[0]}, {sketch_plane_obj.x_axis[1]}, {sketch_plane_obj.x_axis[2]})\n"
            f"- Normal vector ({sketch_plane_obj.normal[0]}, {sketch_plane_obj.normal[1]}, {sketch_plane_obj.normal[2]})\n"
        )
    
    def describe_line(x, y, curr_x, curr_y, loop_list, unquantize, extrude_scale):
        if (x == curr_x) and (y == curr_y):
            return None  # Skip duplicate or invalid points
        if unquantize:
            scale = extrude_scale / (256 / 2 * NORM_FACTOR - 1)
            translate = -(256 / 2)
            x = (x + translate) * scale
            y = (y + translate) * scale
        if len(loop_list) == 0:
            return f"Move to point ({x}, {y})"
        else:
            return f"Draw a line to point ({x}, {y})"
        
    def describe_arc(x, y, curr_x, curr_y, sweep, dir_flag, loop_list, unquantize, extrude_scale):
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
            return f"Move to ({curr_x}, {curr_y}) and draw a three-point arc through midpoint ({mid_point_x}, {mid_point_y}) to endpoint ({end_point_x}, {end_point_y})"
        else:
            return f"Draw a three-point arc through midpoint ({mid_point_x}, {mid_point_y}) to endpoint ({end_point_x}, {end_point_y})"
        
    def describe_circle(x, y, r, loop_list, unquantize, extrude_scale):
        if unquantize:
            scale = extrude_scale / (256 / 2 * NORM_FACTOR - 1)
            translate = -(256 / 2)
            x = (x + translate) * scale
            y = (y + translate) * scale
            r = r * scale
        if len(loop_list) == 0:
            return f"Move to ({x}, {y}) and draw a circle with radius {r}"
        else:
            raise NotImplementedError("Circle with other operations in loop")
    
    def describe_close_loop(loop_operations, loop_num, sketch_num):
        if not loop_operations or all(op is None for op in loop_operations):
            raise TypeError("Empty loop")
        valid_ops = [op for op in loop_operations if op is not None]
        if len(valid_ops) == 0:
            raise TypeError("Empty loop after filtering")
        if len(valid_ops) == 1 and "circle" in valid_ops[0].lower():
            return f"For loop {loop_num} in sketch {sketch_num}, create a closed shape with the following operation:\n- {valid_ops[0]}"
        return f"For loop {loop_num} in sketch {sketch_num}, create a closed shape with the following operations:\n- " + "\n- ".join(valid_ops) + "\n- Close the loop"
    
    def describe_extrude(loops_joined, op, type, dir1, dir2, sketch_num, normal, repeat_sketch, repeat_loops):
        op_name = EXTRUDE_OPERATIONS[op]
        extent_type = EXTENT_TYPE[type]
        loop_refs = ", ".join([f"loop{l}" for l in loops_joined])
        
        if sketch_num == 0:
            if op_name in ["NewBodyFeatureOperation", "JoinFeatureOperation", "CutFeatureOperation", "IntersectFeatureOperation"]:
                if extent_type == "OneSideFeatureExtentType":
                    return f"For sketch {sketch_num}, extrude the shapes ({loop_refs}) by {dir1} units along the normal direction to create a new solid."
                elif extent_type == "SymmetricFeatureExtentType":
                    return f"For sketch {sketch_num}, extrude the shapes ({loop_refs}) symmetrically by {dir1} units in both directions along the normal to create a new solid."
                else:  # TwoSidesFeatureExtentType
                    if dir2 == 0:
                        return describe_extrude(loops_joined, op, EXTENT_TYPE.index("OneSideFeatureExtentType"), dir1, dir2, sketch_num, normal, repeat_sketch, repeat_loops)
                    dir_with_normal = dir1
                    dir_against_normal = -dir2
                    return (
                        f"For sketch {sketch_num}, perform two extrusions for the shapes ({loop_refs}):\n"
                        f"- Extrude by {dir_with_normal} units along the normal direction.\n"
                        f"- Repeat the sketch and extrude by {dir_against_normal} units in the opposite direction.\n"
                        f"Combine both extrusions to form a single solid."
                    )
            else:
                raise NotImplementedError("First body not new body or join")
        else:
            if op_name in ["NewBodyFeatureOperation", "JoinFeatureOperation"]:
                if extent_type == "OneSideFeatureExtentType":
                    return f"For sketch {sketch_num}, extrude the shapes ({loop_refs}) by {dir1} units along the normal direction and union with the existing solid."
                elif extent_type == "SymmetricFeatureExtentType":
                    return f"For sketch {sketch_num}, extrude the shapes ({loop_refs}) symmetrically by {dir1} units in both directions along the normal and union with the existing solid."
                else:  # TwoSidesFeatureExtentType
                    if dir2 == 0:
                        return describe_extrude(loops_joined, op, EXTENT_TYPE.index("OneSideFeatureExtentType"), dir1, dir2, sketch_num, normal, repeat_sketch, repeat_loops)
                    dir_with_normal = dir1
                    dir_against_normal = -dir2
                    return (
                        f"For sketch {sketch_num}, perform two extrusions for the shapes ({loop_refs}):\n"
                        f"- Extrude by {dir_with_normal} units along the normal direction.\n"
                        f"- Repeat the sketch and extrude by {dir_against_normal} units in the opposite direction.\n"
                        f"Union both extrusions with the existing solid."
                    )
            elif op_name == "CutFeatureOperation":
                if extent_type == "OneSideFeatureExtentType":
                    return f"For sketch {sketch_num}, extrude the shapes ({loop_refs}) by {dir1} units along the normal direction and cut from the existing solid."
                elif extent_type == "SymmetricFeatureExtentType":
                    return f"For sketch {sketch_num}, extrude the shapes ({loop_refs}) symmetrically by {dir1} units in both directions along the normal and cut from the existing solid."
                else:
                    raise NotImplementedError("Cut with two-sided extent")
            else:  # IntersectFeatureOperation
                if extent_type == "OneSideFeatureExtentType":
                    return f"For sketch {sketch_num}, extrude the shapes ({loop_refs}) by {dir1} units along the normal direction and intersect with the existing solid."
                elif extent_type == "SymmetricFeatureExtentType":
                    return f"For sketch {sketch_num}, extrude the shapes ({loop_refs}) symmetrically by {dir1} units in both directions along the normal and intersect with the existing solid."
                else:
                    dir_with_normal = dir1
                    dir_against_normal = -dir2
                    return (
                        f"For sketch {sketch_num}, perform two extrusions for the shapes ({loop_refs}):\n"
                        f"- Extrude by {dir_with_normal} units along the normal direction.\n"
                        f"- Repeat the sketch and extrude by {dir_against_normal} units in the opposite direction.\n"
                        f"Intersect both extrusions with the existing solid."
                    )

    def join_loops(loops, sketch_num):
        return list(range(len(loops)))

    # Initiate natural language prompt
    prompt = (
        "Generate a CADQuery Python script to create a 3D model based on the following instructions. "
        "Use the CADQuery library and ensure the script defines workplanes, sketches, and extrusions accurately.\n\n"
    )
    
    sketches, extrudes = split_by_sketches(vecs)
    total_loop_count = 0
    curr_x = 128
    curr_y = 128
    
    for i, sketch in enumerate(sketches):
        extrude = extrudes[i]
        theta, phi, gamma, px, py, pz, scale, dir1, dir2, op, type = extract_extrude_params(extrude, UNQUANTIZE)
        
        if dir1 == 0:
            raise TypeError("Extrude is zero for dir1 or for both directions")
        if dir2 == 0 and type == EXTENT_TYPE.index("TwoSidesFeatureExtentType"):
            raise TypeError("Two-sided extrude with no second extrude value")
        
        sketch_plane = CoordSystem(np.array([px, py, pz]), theta, phi, gamma)
        sketch_plane.denumericalize(256)
        prompt += describe_workplane(sketch_plane, i) + "\n\n"
        
        loops = split_by_loops(sketch)
        loops_in_this_sketch = []
        loop_chunk = ""
        
        for loop in loops:
            loop_ops = []
            for s_ind, sketch_op in enumerate(loop):
                if sketch_op[0] == LINE:
                    point_x = sketch_op[1]
                    point_y = sketch_op[2]
                    line_desc = describe_line(point_x, point_y, curr_x, curr_y, loop_ops, UNQUANTIZE, scale)
                    if line_desc:
                        loop_ops.append(line_desc)
                    curr_x = point_x
                    curr_y = point_y
                elif sketch_op[0] == ARC:
                    end_x = sketch_op[1]
                    end_y = sketch_op[2]
                    sweep_angle = sketch_op[3]
                    directional_flag = sketch_op[4]
                    arc_desc = describe_arc(end_x, end_y, curr_x, curr_y, sweep_angle, directional_flag, loop_ops, UNQUANTIZE, scale)
                    if arc_desc:
                        loop_ops.append(arc_desc)
                    curr_x = end_x
                    curr_y = end_y
                elif sketch_op[0] == CIRCLE:
                    center_x = sketch_op[1]
                    center_y = sketch_op[2]
                    circle_radius = sketch_op[5]
                    circle_desc = describe_circle(center_x, center_y, circle_radius, loop_ops, UNQUANTIZE, scale)
                    loop_ops.append(circle_desc)
                else:
                    raise NotImplementedError("Command not implemented")
            
            loop_desc = describe_close_loop(loop_ops, total_loop_count, i)
            prompt += loop_desc + "\n\n"
            loop_chunk += loop_desc + "\n"
            loops_in_this_sketch.append(total_loop_count)
            total_loop_count += 1
        
        loops_joined = join_loops(loops_in_this_sketch, i)
        extrude_desc = describe_extrude(loops_joined, op, type, dir1, dir2, i, sketch_plane.normal, describe_workplane(sketch_plane, i), loop_chunk)
        prompt += extrude_desc + "\n\n"
    
    # Write the prompt to a text file
    os.makedirs(os.path.dirname(save_prompt_dir), exist_ok=True)
    with open(save_prompt_dir, "w") as file:
        file.write(prompt)
    return

if __name__ == "__main__":
    # Set up save directory for prompts
    root_save_dir = create_save_dir(H5_VEC_FOLDER)
    prefix = '/'.join(H5_VEC_FOLDER.split('/', 2)[:2])
    sub_dirs = [str(i).zfill(4) for i in range(100)]
    
    for sub_dir in sub_dirs:
        code_files_not_generated = 0
        code_files_successfully_generated = 0
        no_code = []
        file_difference_from_deepcad = []
        
        print(f"Processing Subdir: {sub_dir}")
        
        h5_files = glob.glob(f"{H5_VEC_FOLDER}/{sub_dir}/*.h5")
        
        for i, h5_vec_path in enumerate(h5_files):
            print(f"Num: {i}")
            print(f"Path: {h5_vec_path}")
            
            prompt_file_save_path = root_save_dir + h5_vec_path.replace(H5_VEC_FOLDER, "").rsplit(".", 1)[0] + ".txt"
            
            h5_vec = extract_h5_file(h5_vec_path)
            
            try:
                convert_h5_to_cadquery(h5_vec, prompt_file_save_path)
                code_files_successfully_generated += 1
            except TypeError as e:
                print(f"ERROR: {h5_vec_path} NO GENERATION: {e}")
                code_files_not_generated += 1
                no_code.append(h5_vec_path.replace(H5_VEC_FOLDER, "").rsplit(".", 1)[0])
                if os.path.exists(f"{prefix}/deepcad_stl" + h5_vec_path.replace(H5_VEC_FOLDER, "").rsplit(".", 1)[0] + ".stl"):
                    file_difference_from_deepcad.append("prompt: " + h5_vec_path.replace(H5_VEC_FOLDER, "").rsplit(".", 1)[0])
        
        print(f"Total number of h5_vec files: {len(h5_files)}")
        print(f"Successful prompt file generations: {code_files_successfully_generated}")
        print(f"Prompt file fails: {code_files_not_generated}")
        
        with open(f"{prefix}/logs/prompt_issues_{sub_dir}.txt", "w") as f:
            f.write("\n".join(no_code))
        
        with open(f"{prefix}/logs/log_files_{sub_dir}.txt", "w") as f:
            f.write("\n".join(file_difference_from_deepcad))