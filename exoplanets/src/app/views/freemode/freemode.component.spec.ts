import { ComponentFixture, TestBed } from '@angular/core/testing';

import { FreemodeComponent } from './freemode.component';

describe('FreemodeComponent', () => {
  let component: FreemodeComponent;
  let fixture: ComponentFixture<FreemodeComponent>;

  beforeEach(async () => {
    await TestBed.configureTestingModule({
      imports: [FreemodeComponent]
    })
    .compileComponents();

    fixture = TestBed.createComponent(FreemodeComponent);
    component = fixture.componentInstance;
    fixture.detectChanges();
  });

  it('should create', () => {
    expect(component).toBeTruthy();
  });
});
