import time 
import fnmatch
from pathlib import Path
from datetime import datetime

from shapely.wkt import loads
from typing import Tuple, List
from geopy.distance import geodesic

class DataPreProcessor:

    @staticmethod
    def parse_linestring(linestring: str) -> List[Tuple[float, float]]:
        """
        Parses a LINESTRING input and extracts all geographic coordinates.

        Args:
            linestring (str): A WKT LINESTRING representing multiple geographic points.

        Returns:
            List[Tuple[float, float]]: A list of coordinate tuples (longitude, latitude).
        """
        line = loads(linestring)  # Parse the WKT LINESTRING
        return list(line.coords)  # Extract coordinates

    @staticmethod
    def calculate_distance(coords: List[Tuple[float, float]]) -> float:
        """
        Calculates the total geodesic distance along a set of geographic coordinates.

        Args:
            coords (List[Tuple[float, float]]): A list of coordinate tuples (longitude, latitude).

        Returns:
            float: Total distance in meters.
        """
        total_distance = 0.0
        for i in range(len(coords) - 1):
            total_distance += geodesic(coords[i][::-1], coords[i + 1][::-1]).meters  # Reverse to (lat, lon) for geopy
        return total_distance
    
    @classmethod
    def process_geometry(cls, linestring: str) -> float:
        """
        Processes a LINESTRING input and calculates the geodesic distance between the two geographic coordinates.

        Args:
            linestring (str): A WKT LINESTRING representing two geographic points.

        Returns:
            float: Distance in meters.
        """
        coordinates = cls.parse_linestring(linestring)  # Extract coordinates
        return cls.calculate_distance(coordinates)  # Calculate distance and return

def list_files(dir: str = './', 
               pattern: str = "*",
               exclude_pattern: str = None,
               on_date: str = None,
               before_date: str = None,
               after_date: str = None,
               mod_time_min: float = 100,
               mod_time_max: float = None) -> List[Path]:
    """List files with optional date/hour/minute filtering."""
    
    print(f"Listing files in {dir} pattern='{pattern}', exclude='{exclude_pattern}', "
          f"mod_time_min={mod_time_min}, mod_time_max={mod_time_max}, on_date={on_date}")

    target_dt = None
    precision = None  # 'day', 'hour', 'minute'

    # Parse flexible on_date
    if on_date:
        for fmt, p in [
            ("%Y-%m-%d %H:%M", "minute"),
            ("%Y-%m-%d %H", "hour"),
            ("%Y-%m-%d", "day"),
        ]:
            try:
                target_dt = datetime.strptime(on_date, fmt)
                precision = p
                break
            except ValueError:
                continue
        if target_dt is None:
            raise ValueError("on_date must be 'YYYY-MM-DD', 'YYYY-MM-DD HH', or 'YYYY-MM-DD HH:MM'")

    if before_date:
        for fmt, p in [
            ("%Y-%m-%d %H:%M", "minute"),
            ("%Y-%m-%d %H", "hour"),
            ("%Y-%m-%d", "day"),
        ]:
            try:
                before_dt = datetime.strptime(before_date, fmt)
                precision = p
                break
            except ValueError:
                continue

    if after_date:
        for fmt, p in [
            ("%Y-%m-%d %H:%M", "minute"),
            ("%Y-%m-%d %H", "hour"),
            ("%Y-%m-%d", "day"),
        ]:
            try:
                after_dt = datetime.strptime(after_date, fmt)
                precision = p
                break
            except ValueError:
                continue


    def matches_date(file_mtime: float) -> bool:
        if not target_dt:
            return True

        file_dt = datetime.fromtimestamp(file_mtime)

        if precision == "day":
            return file_dt.date() == target_dt.date()

        elif precision == "hour":
            return (
                file_dt.year == target_dt.year and
                file_dt.month == target_dt.month and
                file_dt.day == target_dt.day and
                file_dt.hour == target_dt.hour
            )

        elif precision == "minute":
            return (
                file_dt.year == target_dt.year and
                file_dt.month == target_dt.month and
                file_dt.day == target_dt.day and
                file_dt.hour == target_dt.hour and
                file_dt.minute == target_dt.minute
            )

        return True

    files = []
    
    if before_date:
        cutoff_time = before_dt.timestamp()
        for f in Path(dir).glob(pattern):
            mtime = f.stat().st_mtime
            if (
                mtime < cutoff_time and
                (exclude_pattern is None or not fnmatch.fnmatch(f.name, exclude_pattern)) and
                matches_date(mtime)
            ):
                files.append(f)
        return files
            
    if after_date:
        cutoff_time = after_dt.timestamp()
        for f in Path(dir).glob(pattern):
            mtime = f.stat().st_mtime
            if (
                mtime > cutoff_time and
                (exclude_pattern is None or not fnmatch.fnmatch(f.name, exclude_pattern)) and
                matches_date(mtime)
            ):
                files.append(f)
        return files
    
    if on_date:
        for f in Path(dir).glob(pattern):
            mtime = f.stat().st_mtime
            if (
                matches_date(mtime) and
                (exclude_pattern is None or not fnmatch.fnmatch(f.name, exclude_pattern))
            ):
                files.append(f)
        return files

    if mod_time_max is None:
        cutoff_time = time.time() - mod_time_min
        for f in Path(dir).glob(pattern):
            mtime = f.stat().st_mtime
            if (
                mtime < cutoff_time and
                (exclude_pattern is None or not fnmatch.fnmatch(f.name, exclude_pattern))
            ):
                files.append(f)
    else:
        cutoff_time_min = time.time() - mod_time_max
        cutoff_time_max = time.time() - mod_time_min
        for f in Path(dir).glob(pattern):
            mtime = f.stat().st_mtime
            if (
                cutoff_time_min < mtime < cutoff_time_max and
                (exclude_pattern is None or not fnmatch.fnmatch(f.name, exclude_pattern))
            ):
                files.append(f)

    return files