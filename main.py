import math
import json
from datetime import datetime
from typing import Literal, List, Dict, Type, Optional, Tuple
from abc import ABC, abstractmethod
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator, ConfigDict
from sqlalchemy import create_engine, Column, Integer, Text, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker

DATABASE_URL = "sqlite:///./ph_calculator.db"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

KW = 1.0e-14
MIN_CONCENTRATION_THRESHOLD = 1e-10

class Calculation(Base):
    __tablename__ = "calculations"
    
    id = Column(Integer, primary_key=True, index=True)
    endpoint = Column(Text, nullable=False)
    input_json = Column(Text, nullable=False)
    output_json = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

Base.metadata.create_all(bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def round_4(value: float) -> float:
    return round(value, 4)

def clamp_ph(ph: float) -> float:
    return max(0.0, min(14.0, ph))

class AcidCalculationStrategy(ABC):
    acid_type: str
    h_equivalents: int
    display_name: str
    description: str
    
    @abstractmethod
    def calculate_ph(self, concentration: float) -> Tuple[float, float, str]:
        pass
    
    @abstractmethod
    def calculate_ph_before_equivalence(self, 
                                          acid_initial_concentration: float,
                                          acid_volume_l: float,
                                          base_concentration: float,
                                          base_volume_l: float,
                                          total_volume_l: float) -> float:
        pass
    
    @abstractmethod
    def calculate_ph_at_equivalence(self,
                                     acid_initial_concentration: float,
                                     acid_volume_l: float,
                                     total_volume_l: float) -> float:
        pass
    
    def calculate_ph_after_equivalence(self,
                                        excess_oh_moles: float,
                                        total_volume_l: float) -> float:
        oh_concentration = excess_oh_moles / total_volume_l
        
        if oh_concentration < 1e-10:
            oh_concentration = 1e-7
        elif oh_concentration < 1e-6:
            oh_concentration = math.sqrt(KW + oh_concentration * oh_concentration)
        
        if oh_concentration <= 0:
            oh_concentration = 1e-7
        
        poh = -math.log10(oh_concentration)
        ph = 14 - poh
        return round_4(clamp_ph(ph))

class StrongAcidStrategyBase(AcidCalculationStrategy):
    
    def _calculate_strong_ph(self, concentration: float) -> Tuple[float, float, str]:
        if concentration < MIN_CONCENTRATION_THRESHOLD:
            raise ValueError(f"浓度 {concentration} 过低，无法精确计算")
        
        h_concentration = self.h_equivalents * concentration
        
        if h_concentration < 1e-7:
            h_total = math.sqrt(KW + h_concentration * h_concentration) \
                if h_concentration > 0 else 1e-7
            method = "极稀强酸，考虑水的电离"
            h_concentration = h_total
        else:
            if self.h_equivalents == 1:
                method = f"{self.display_name}: 强酸完全电离, [H⁺] = 浓度"
            else:
                method = f"{self.display_name}: 强酸完全电离, [H⁺] = {self.h_equivalents} × 浓度"
        
        if h_concentration <= 0:
            h_concentration = 1e-7
        
        ph = -math.log10(h_concentration)
        ph = clamp_ph(ph)
        
        return round_4(ph), round_4(h_concentration), method

    def calculate_ph(self, concentration: float) -> Tuple[float, float, str]:
        return self._calculate_strong_ph(concentration)
    
    def _calculate_strong_buffer_ph(self, 
                                     remaining_h_moles: float,
                                     total_volume_l: float) -> float:
        if total_volume_l <= 0:
            return 7.0
        
        h = remaining_h_moles / total_volume_l
        
        if h < 1e-10:
            h = 1e-7
        elif h < 1e-6:
            h = math.sqrt(KW + h * h)
        
        if h <= 0:
            h = 1e-7
        
        ph = -math.log10(h)
        return round_4(clamp_ph(ph))

    def calculate_ph_before_equivalence(self,
                                          acid_initial_concentration: float,
                                          acid_volume_l: float,
                                          base_concentration: float,
                                          base_volume_l: float,
                                          total_volume_l: float) -> float:
        moles_acid_total = self.h_equivalents * acid_initial_concentration * acid_volume_l
        moles_base_added = base_concentration * base_volume_l
        remaining_h_moles = moles_acid_total - moles_base_added
        
        return self._calculate_strong_buffer_ph(remaining_h_moles, total_volume_l)

    def calculate_ph_at_equivalence(self,
                                     acid_initial_concentration: float,
                                     acid_volume_l: float,
                                     total_volume_l: float) -> float:
        return 7.0000

class HClStrategy(StrongAcidStrategyBase):
    acid_type = "HCl"
    h_equivalents = 1
    display_name = "盐酸"
    description = "一元强酸，完全电离，[H⁺] = c(HCl)"

class H2SO4Strategy(StrongAcidStrategyBase):
    acid_type = "H2SO4"
    h_equivalents = 2
    display_name = "硫酸"
    description = "二元强酸（简化模型），完全电离，[H⁺] = 2 × c(H₂SO₄)"

class CH3COOHStrategy(AcidCalculationStrategy):
    acid_type = "CH3COOH"
    h_equivalents = 1
    display_name = "醋酸"
    description = "一元弱酸，Ka = 1.8×10⁻⁵，使用精确二次方程计算"
    
    KA = 1.8e-5
    PKA = -math.log10(KA)
    KB = KW / KA
    
    def _calculate_weak_ph_exact(self, c: float) -> Tuple[float, float, str]:
        if c < MIN_CONCENTRATION_THRESHOLD:
            raise ValueError(f"浓度 {c} 过低，无法精确计算")
        
        if c <= 0:
            return 7.0, 1e-7, "极稀溶液，近似中性"
        
        ratio_c_ka = c / self.KA
        approx_h = math.sqrt(self.KA * c)
        
        if ratio_c_ka >= 500 and approx_h >= 1e-6:
            method = f"{self.display_name}: 弱酸近似, [H⁺] = √(Ka×c), c/Ka={ratio_c_ka:.1f}≥500"
            return round_4(-math.log10(approx_h)), round_4(approx_h), method
        
        if approx_h < 1e-7:
            h_concentration = math.sqrt(self.KA * c + KW)
            method = f"{self.display_name}: 水的电离主导，考虑 Kw"
        else:
            a = 1.0
            b = self.KA
            c_eq = -(self.KA * c + KW)
            
            discriminant = b * b - 4 * a * c_eq
            if discriminant < 0:
                discriminant = 0
            
            h_concentration = (-b + math.sqrt(discriminant)) / (2 * a)
            method = f"{self.display_name}: 弱酸精确计算, 二次方程求解, c/Ka={ratio_c_ka:.1f}"
        
        if h_concentration <= 0:
            h_concentration = 1e-7
        
        ph = -math.log10(h_concentration)
        ph = clamp_ph(ph)
        
        return round_4(ph), round_4(h_concentration), method

    def calculate_ph(self, concentration: float) -> Tuple[float, float, str]:
        return self._calculate_weak_ph_exact(concentration)

    def calculate_ph_before_equivalence(self,
                                          acid_initial_concentration: float,
                                          acid_volume_l: float,
                                          base_concentration: float,
                                          base_volume_l: float,
                                          total_volume_l: float) -> float:
        moles_acid_initial = acid_initial_concentration * acid_volume_l
        moles_base_consumed = base_concentration * base_volume_l
        
        moles_acid_remaining = moles_acid_initial - moles_base_consumed
        moles_acetate_formed = moles_base_consumed
        
        if moles_acid_remaining > 0 and moles_acetate_formed > 0:
            ratio = moles_acetate_formed / moles_acid_remaining
            ph = self.PKA + math.log10(ratio)
            return round_4(clamp_ph(ph))
        
        if moles_acid_remaining <= 0:
            acetate_concentration = moles_acetate_formed / total_volume_l
            return self._calculate_acetate_hydrolysis_ph(acetate_concentration)
        
        if moles_acetate_formed <= 0:
            remaining_concentration = moles_acid_remaining / total_volume_l
            ph, _, _ = self.calculate_ph(remaining_concentration)
            return ph
        
        return 7.0000

    def _calculate_acetate_hydrolysis_ph(self, acetate_concentration: float) -> float:
        if acetate_concentration < 1e-10:
            return 7.0000
        
        c_kb = acetate_concentration / self.KB
        
        if c_kb >= 500:
            oh_concentration = math.sqrt(self.KB * acetate_concentration)
        else:
            a = 1.0
            b = self.KB
            c_eq = -(self.KB * acetate_concentration)
            discriminant = b * b - 4 * a * c_eq
            oh_concentration = (-b + math.sqrt(discriminant)) / (2 * a)
        
        if oh_concentration < 1e-10:
            oh_concentration = 1e-7
        
        poh = -math.log10(oh_concentration)
        ph = 14 - poh
        return round_4(clamp_ph(ph))

    def calculate_ph_at_equivalence(self,
                                     acid_initial_concentration: float,
                                     acid_volume_l: float,
                                     total_volume_l: float) -> float:
        moles_acetate = acid_initial_concentration * acid_volume_l
        acetate_concentration = moles_acetate / total_volume_l
        
        return self._calculate_acetate_hydrolysis_ph(acetate_concentration)

class AcidStrategyRegistry:
    _strategies: Dict[str, AcidCalculationStrategy] = {}
    _acid_type_names: List[str] = []
    
    @classmethod
    def register(cls, strategy_class: Type[AcidCalculationStrategy]) -> Type[AcidCalculationStrategy]:
        strategy_instance = strategy_class()
        cls._strategies[strategy_instance.acid_type] = strategy_instance
        cls._acid_type_names.append(strategy_instance.acid_type)
        return strategy_class
    
    @classmethod
    def get(cls, acid_type: str) -> Optional[AcidCalculationStrategy]:
        return cls._strategies.get(acid_type)
    
    @classmethod
    def get_or_raise(cls, acid_type: str) -> AcidCalculationStrategy:
        strategy = cls.get(acid_type)
        if strategy is None:
            raise ValueError(f"不支持的酸类型: {acid_type}。支持的类型: {cls.get_supported_types()}")
        return strategy
    
    @classmethod
    def get_supported_types(cls) -> List[str]:
        return cls._acid_type_names.copy()
    
    @classmethod
    def get_literal_type(cls) -> type:
        types = tuple(cls._acid_type_names)
        return Literal[types] if types else Literal[""]

@AcidStrategyRegistry.register
class HClStrategy(HClStrategy):
    pass

@AcidStrategyRegistry.register
class H2SO4Strategy(H2SO4Strategy):
    pass

@AcidStrategyRegistry.register
class CH3COOHStrategy(CH3COOHStrategy):
    pass

SupportedAcidTypes = AcidStrategyRegistry.get_literal_type()

ACID_TYPES = Literal["HCl", "H2SO4", "CH3COOH"]

class PHRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    
    acid_type: SupportedAcidTypes = Field(
        ..., 
        description=f"酸的类型。支持: {', '.join(AcidStrategyRegistry.get_supported_types())}"
    )
    concentration: float = Field(..., gt=0, le=10, description="浓度 (mol/L), 0 < 浓度 ≤ 10")
    volume: float = Field(..., ge=1, description="体积 (毫升), 至少 1 毫升")
    
    @field_validator("concentration")
    def validate_concentration(cls, v):
        if v <= 0 or v > 10:
            raise ValueError("浓度必须大于 0 且不超过 10 mol/L")
        if v < MIN_CONCENTRATION_THRESHOLD:
            raise ValueError(f"浓度不能小于 {MIN_CONCENTRATION_THRESHOLD} mol/L")
        return v
    
    @field_validator("volume")
    def validate_volume(cls, v):
        if v < 1:
            raise ValueError("体积至少为 1 毫升")
        return v

class PHResponse(BaseModel):
    acid_type: str
    acid_name: str
    acid_description: str
    concentration: float
    volume: float
    ph_value: float
    hydrogen_ion_concentration: float
    calculation_method: str

class TitrationPoint(BaseModel):
    volume_added: float
    ph: float

class TitrationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    
    acid_type: SupportedAcidTypes = Field(
        ..., 
        description=f"酸的类型。支持: {', '.join(AcidStrategyRegistry.get_supported_types())}"
    )
    acid_concentration: float = Field(..., gt=0, le=10, description="酸的浓度 (mol/L)")
    acid_volume: float = Field(..., ge=1, description="酸的体积 (毫升)")
    base_concentration: float = Field(..., gt=0, le=10, description="碱的浓度 (mol/L)")
    
    @field_validator("acid_concentration", "base_concentration")
    def validate_concentrations(cls, v):
        if v <= 0 or v > 10:
            raise ValueError("浓度必须大于 0 且不超过 10 mol/L")
        if v < MIN_CONCENTRATION_THRESHOLD:
            raise ValueError(f"浓度不能小于 {MIN_CONCENTRATION_THRESHOLD} mol/L")
        return v
    
    @field_validator("acid_volume")
    def validate_acid_volume(cls, v):
        if v < 1:
            raise ValueError("酸体积至少为 1 毫升")
        return v

class TitrationResponse(BaseModel):
    acid_type: str
    acid_name: str
    acid_description: str
    acid_concentration: float
    acid_volume: float
    base_concentration: float
    equivalence_volume: float
    data_points: List[TitrationPoint]
    total_points: int

class HistoryRecord(BaseModel):
    id: int
    endpoint: str
    input_data: dict
    output_data: dict
    created_at: str

    class Config:
        from_attributes = True

class TitrationCalculator:
    @staticmethod
    def calculate_equivalence_volume(strategy: AcidCalculationStrategy,
                                      acid_concentration: float,
                                      acid_volume: float,
                                      base_concentration: float) -> float:
        h_equivalents = strategy.h_equivalents
        acid_volume_l = acid_volume / 1000
        
        moles_acid = acid_concentration * acid_volume_l
        moles_base_needed = h_equivalents * moles_acid
        volume_base_needed = (moles_base_needed / base_concentration) * 1000
        
        return volume_base_needed
    
    @staticmethod
    def calculate_ph_at_volume(strategy: AcidCalculationStrategy,
                                acid_concentration: float,
                                acid_volume: float,
                                base_concentration: float,
                                volume_base_added: float) -> float:
        acid_volume_l = acid_volume / 1000
        base_volume_l = volume_base_added / 1000
        
        total_volume_l = acid_volume_l + base_volume_l
        
        if total_volume_l <= 0:
            return 7.0
        
        h_equivalents = strategy.h_equivalents
        moles_acid_total = h_equivalents * acid_concentration * acid_volume_l
        moles_base_added = base_concentration * base_volume_l
        
        moles_diff = moles_base_added - moles_acid_total
        
        if abs(moles_diff) < 1e-12:
            return strategy.calculate_ph_at_equivalence(
                acid_concentration, acid_volume_l, total_volume_l
            )
        elif moles_diff < 0:
            return strategy.calculate_ph_before_equivalence(
                acid_concentration, acid_volume_l,
                base_concentration, base_volume_l, total_volume_l
            )
        else:
            return strategy.calculate_ph_after_equivalence(
                moles_diff, total_volume_l
            )
    
    @staticmethod
    def calculate_curve(strategy: AcidCalculationStrategy,
                        acid_concentration: float,
                        acid_volume: float,
                        base_concentration: float,
                        num_points: int = 20) -> Tuple[float, List[TitrationPoint]]:
        eq_volume = TitrationCalculator.calculate_equivalence_volume(
            strategy, acid_concentration, acid_volume, base_concentration
        )
        max_volume = 2 * eq_volume
        
        if num_points < 2:
            num_points = 2
        
        volumes = []
        
        step = max_volume / (num_points - 1)
        for i in range(num_points):
            if i == 0:
                v = 0.0
            elif i == num_points - 1:
                v = max_volume
            else:
                v = step * i
            volumes.append(v)
        
        eq_included = False
        eq_tolerance = min(eq_volume * 0.01, 0.001) if eq_volume > 0 else 0.001
        
        for v in volumes:
            if abs(v - eq_volume) < eq_tolerance:
                eq_included = True
                break
        
        if not eq_included and eq_volume > 0:
            min_dist = float('inf')
            min_idx = 0
            for i, v in enumerate(volumes):
                dist = abs(v - eq_volume)
                if dist < min_dist:
                    min_dist = dist
                    min_idx = i
            
            if min_idx > 0 and min_idx < len(volumes) - 1:
                volumes[min_idx] = eq_volume
        
        points = []
        for v in volumes:
            ph = TitrationCalculator.calculate_ph_at_volume(
                strategy, acid_concentration, acid_volume,
                base_concentration, v
            )
            points.append(TitrationPoint(
                volume_added=round_4(v),
                ph=ph
            ))
        
        points.sort(key=lambda p: p.volume_added)
        
        return eq_volume, points

app = FastAPI(
    title="化学溶液 pH 计算器",
    description=f"一个用于化学溶液 pH 计算和酸碱滴定模拟的 FastAPI 服务。\n\n支持的酸类型:\n" + 
    "\n".join([f"- **{s.acid_type}** ({s.display_name}): {s.description}" 
              for s in AcidStrategyRegistry._strategies.values()]),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def save_calculation(db, endpoint: str, input_data: dict, output_data: dict):
    try:
        record = Calculation(
            endpoint=endpoint,
            input_json=json.dumps(input_data, ensure_ascii=False),
            output_json=json.dumps(output_data, ensure_ascii=False)
        )
        db.add(record)
        db.commit()
    except Exception as e:
        print(f"保存记录失败: {e}")
        db.rollback()

@app.post("/api/calculate/ph", 
          response_model=PHResponse,
          summary="计算酸溶液 pH 值",
          description="根据酸的类型、浓度和体积计算溶液的 pH 值。使用策略模式，便于扩展新酸类型。")
async def calculate_ph(request: PHRequest):
    """
    计算酸溶液的 pH 值:
    
    使用 **策略模式** 设计，每种酸有独立的计算策略类。
    
    当前支持的酸类型:
    """
    try:
        strategy = AcidStrategyRegistry.get_or_raise(request.acid_type)
        
        ph, h_concentration, method = strategy.calculate_ph(request.concentration)
        
        response_data = {
            "acid_type": strategy.acid_type,
            "acid_name": strategy.display_name,
            "acid_description": strategy.description,
            "concentration": request.concentration,
            "volume": request.volume,
            "ph_value": ph,
            "hydrogen_ion_concentration": h_concentration,
            "calculation_method": method
        }
        
        input_data = request.model_dump()
        
        db = next(get_db())
        save_calculation(db, "/api/calculate/ph", input_data, response_data)
        
        return PHResponse(**response_data)
    
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"计算错误: {str(e)}")

@app.post("/api/calculate/titration", 
          response_model=TitrationResponse,
          summary="模拟酸碱滴定曲线",
          description="模拟强酸/弱酸的滴定曲线，返回 20 个数据点，确保等当点精确包含。")
async def calculate_titration(request: TitrationRequest):
    """
    模拟酸碱滴定曲线:
    
    使用 **策略模式**，各酸类型自定义滴定各阶段的 pH 计算:
    
    1. **等当点前**: 策略类的 `calculate_ph_before_equivalence()`
       - 强酸: 直接计算剩余 [H⁺]
       - 弱酸: Henderson-Hasselbalch 缓冲方程
    
    2. **等当点**: 策略类的 `calculate_ph_at_equivalence()`
       - 强酸: pH = 7
       - 弱酸: 盐水解精确计算
    
    3. **等当点后**: 通用 `calculate_ph_after_equivalence()`
       - 过量 OH⁻ 计算
    """
    try:
        strategy = AcidStrategyRegistry.get_or_raise(request.acid_type)
        
        eq_volume, points = TitrationCalculator.calculate_curve(
            strategy=strategy,
            acid_concentration=request.acid_concentration,
            acid_volume=request.acid_volume,
            base_concentration=request.base_concentration,
            num_points=20
        )
        
        response_data = {
            "acid_type": strategy.acid_type,
            "acid_name": strategy.display_name,
            "acid_description": strategy.description,
            "acid_concentration": request.acid_concentration,
            "acid_volume": request.acid_volume,
            "base_concentration": request.base_concentration,
            "equivalence_volume": round_4(eq_volume),
            "data_points": points,
            "total_points": len(points)
        }
        
        input_data = request.model_dump()
        
        db = next(get_db())
        save_calculation(db, "/api/calculate/titration", input_data, response_data)
        
        return TitrationResponse(**response_data)
    
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"计算错误: {str(e)}")

@app.get("/api/history", 
         response_model=List[HistoryRecord],
         summary="获取计算历史记录",
         description="获取所有计算请求的历史记录，按创建时间倒序排列。")
async def get_history(
    limit: int = Query(100, ge=1, le=1000, description="返回记录数量限制，默认 100 条")
):
    try:
        db = next(get_db())
        records = db.query(Calculation).order_by(Calculation.created_at.desc()).limit(limit).all()
        
        result = []
        for record in records:
            try:
                input_data = json.loads(record.input_json)
            except:
                input_data = {"raw": record.input_json}
            
            try:
                output_data = json.loads(record.output_json)
            except:
                output_data = {"raw": record.output_json}
            
            result.append(HistoryRecord(
                id=record.id,
                endpoint=record.endpoint,
                input_data=input_data,
                output_data=output_data,
                created_at=record.created_at.isoformat() if record.created_at else ""
            ))
        
        return result
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"获取历史记录失败: {str(e)}")

@app.delete("/api/history", 
            summary="清空历史记录",
            description="删除所有计算历史记录。此操作不可恢复。")
async def clear_history():
    try:
        db = next(get_db())
        count = db.query(Calculation).count()
        db.query(Calculation).delete()
        db.commit()
        
        return {
            "message": "历史记录已清空",
            "deleted_count": count
        }
    
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"清空历史记录失败: {str(e)}")

@app.get("/", summary="健康检查")
async def root():
    return {
        "status": "ok",
        "service": "pH Calculator API",
        "version": "1.0.0",
        "strategy_pattern": "active",
        "supported_acids": [
            {
                "type": s.acid_type,
                "name": s.display_name,
                "description": s.description,
                "h_equivalents": s.h_equivalents
            }
            for s in AcidStrategyRegistry._strategies.values()
        ],
        "docs_url": "/docs"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
